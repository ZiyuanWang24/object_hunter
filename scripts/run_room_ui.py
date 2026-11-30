"""Interactive living-room scene with a movable MuJoCo camera and tracker."""

from __future__ import annotations

import queue
import sys
import threading
import time
from pathlib import Path

import cv2
import mujoco
import numpy as np
import tkinter as tk
from PIL import Image, ImageTk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from objecthunter.tracker import MultiObjectTracker
from objecthunter.types import Detection, Lifecycle
from living_room import ROOM_EMBEDDINGS, ROOM_TARGETS, ROOM_XML


def _pixel_to_table(scene: mujoco.MjvScene, pixel_x: float, pixel_y: float, width: int, height: int, table_z: float = 0.755) -> np.ndarray | None:
    """Cast a rendered pixel onto the tabletop plane using MuJoCo's camera."""
    if width <= 0 or height <= 0:
        return None
    camera = scene.camera[0]
    rel_x = float(np.clip(pixel_x / width, 0.0, 1.0))
    rel_y = 1.0 - float(np.clip(pixel_y / height, 0.0, 1.0))
    vertical_half = 0.5 * (camera.frustum_top - camera.frustum_bottom)
    horizontal_half = vertical_half * (width / height)
    right = np.cross(camera.forward, camera.up)
    right_norm = np.linalg.norm(right)
    if right_norm < 1e-8:
        return None
    right /= right_norm
    direction = (
        camera.forward * camera.frustum_near
        + right * ((2.0 * rel_x - 1.0) * horizontal_half)
        + camera.up * ((2.0 * rel_y - 1.0) * vertical_half)
    )
    if abs(direction[2]) < 1e-8:
        return None
    distance = (table_z - camera.pos[2]) / direction[2]
    if distance <= 0.0:
        return None
    return camera.pos + distance * direction


class LivingRoomLab:
    def __init__(self) -> None:
        self.root = tk.Tk()
        self.root.title("ObjectHunter - Living Room 3-D Lab")
        # Keep the first window usable on a normal 1080p display.  The render
        # panel expands with the window, so a large fixed size can clip the
        # controls and make the app look unresponsive.
        self.root.geometry("1220x780")
        self.root.minsize(1000, 680)
        self.root.configure(bg="#111827")
        self.target_var = tk.StringVar(value="mug")
        self.status_var = tk.StringVar(value="Enter mug, bottle, book, or keys")
        self.location_var = tk.StringVar(value="Waiting for target")
        self.lifecycle_var = tk.StringVar(value="NOT FOUND")
        self.metrics_var = tk.StringVar(value="FPS -   Latency -   Re-ID 0")
        self.latest: queue.Queue = queue.Queue(maxsize=1)
        self.commands: queue.Queue[str] = queue.Queue()
        self.stop_event = threading.Event()
        self.worker: threading.Thread | None = None
        self.worker_error: str | None = None
        self.last_command = ""
        self.image = None
        self.image_label = None
        self.last_frame_data = None
        self.resize_pending = True
        self.display_size = (960, 540)
        self.dragging = False
        self._build_layout()
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.after(50, self._refresh)
        self.root.after(250, self.start)

    def _build_layout(self) -> None:
        header = tk.Frame(self.root, bg="#111827", padx=18, pady=12)
        header.pack(fill="x")
        tk.Label(header, text="ObjectHunter", fg="#f9fafb", bg="#111827", font=("Segoe UI", 22, "bold")).pack(side="left")
        tk.Label(header, text="Living-room movable-camera lab", fg="#60a5fa", bg="#111827", font=("Segoe UI", 12)).pack(side="left", padx=18)

        controls = tk.Frame(self.root, bg="#1f2937", padx=12, pady=9)
        controls.pack(fill="x", padx=14)
        tk.Label(controls, text="Target:", fg="#e5e7eb", bg="#1f2937", font=("Segoe UI", 11, "bold")).pack(side="left")
        entry = tk.Entry(controls, textvariable=self.target_var, width=10, font=("Segoe UI", 11))
        entry.pack(side="left", padx=7)
        entry.bind("<Return>", lambda _event: self.start())
        buttons = [
            ("Start", self.start, "#16a34a"), ("Stop", self.stop, "#dc2626"), ("Reset", self.reset, "#374151"),
            ("Occlude", lambda: self._command("hide", "Occlusion enabled"), "#b45309"), ("Reveal", lambda: self._command("show", "Target revealed"), "#0891b2"),
            ("Orbit left", lambda: self._command("orbit_left", "Camera orbit left"), "#7c3aed"),
            ("Orbit right", lambda: self._command("orbit_right", "Camera orbit right"), "#7c3aed"),
            ("Zoom +", lambda: self._command("zoom_in", "Camera zoom in"), "#9333ea"),
            ("Zoom -", lambda: self._command("zoom_out", "Camera zoom out"), "#9333ea"),
            ("Pan left", lambda: self._command("pan_left", "Camera pan left"), "#2563eb"),
            ("Pan right", lambda: self._command("pan_right", "Camera pan right"), "#2563eb"),
            ("Pan forward", lambda: self._command("pan_forward", "Camera pan forward"), "#2563eb"),
            ("Pan back", lambda: self._command("pan_back", "Camera pan back"), "#2563eb"),
        ]
        for label, command, color in buttons:
            tk.Button(controls, text=label, command=command, bg=color, fg="white", relief="flat", padx=7, pady=4).pack(side="left", padx=2)
        tk.Label(controls, textvariable=self.status_var, fg="#fbbf24", bg="#1f2937", font=("Segoe UI", 10)).pack(side="right")

        object_controls = tk.Frame(self.root, bg="#111827", padx=14, pady=0)
        object_controls.pack(fill="x", pady=(0, 7))
        tk.Label(object_controls, text="Move selected target:", fg="#e5e7eb", bg="#111827", font=("Segoe UI", 10, "bold")).pack(side="left")
        object_buttons = [
            ("X -", "move_left", "#15803d"), ("X +", "move_right", "#15803d"),
            ("Y -", "move_back", "#15803d"), ("Y +", "move_forward", "#15803d"),
        ]
        for label, command, color in object_buttons:
            tk.Button(
                object_controls, text=label, command=lambda c=command, l=label: self._command(c, f"Target moved {l}"),
                bg=color, fg="white", relief="flat", padx=10, pady=3,
            ).pack(side="left", padx=2)
        tk.Label(object_controls, text="Moves the selected object on the tabletop plane", fg="#9ca3af", bg="#111827", font=("Segoe UI", 9)).pack(side="left", padx=10)

        body = tk.Frame(self.root, bg="#111827", padx=14, pady=14)
        body.pack(fill="both", expand=True)
        left = tk.Frame(body, bg="#030712", padx=6, pady=6)
        left.pack(side="left", fill="both", expand=True)
        tk.Label(left, text="MOVABLE 3-D MUJOCO ROOM CAMERA", fg="#d1d5db", bg="#030712", font=("Segoe UI", 10, "bold")).pack(anchor="w")
        self.image_label = tk.Label(left, bg="#030712")
        self.image_label.pack(fill="both", expand=True)
        self.image_label.bind("<Configure>", self._on_image_configure)
        self.image_label.bind("<ButtonPress-1>", self._on_mouse_down)
        self.image_label.bind("<B1-Motion>", self._on_mouse_drag)
        self.image_label.bind("<ButtonRelease-1>", self._on_mouse_up)

        right = tk.Frame(body, bg="#1f2937", width=360, padx=14, pady=14)
        right.pack(side="right", fill="y", padx=(14, 0))
        right.pack_propagate(False)
        tk.Label(right, text="TARGET LOCATION", fg="#f9fafb", bg="#1f2937", font=("Segoe UI", 12, "bold")).pack(anchor="w")
        tk.Label(right, textvariable=self.location_var, fg="#4ade80", bg="#1f2937", font=("Consolas", 22, "bold"), pady=8).pack(anchor="w")
        tk.Label(right, textvariable=self.lifecycle_var, fg="#fbbf24", bg="#1f2937", font=("Segoe UI", 12)).pack(anchor="w")
        tk.Label(right, textvariable=self.metrics_var, fg="#d1d5db", bg="#1f2937", font=("Consolas", 10), pady=10).pack(anchor="w")
        tk.Label(right, text="ROOM OBJECTS", fg="#f9fafb", bg="#1f2937", font=("Segoe UI", 12, "bold"), pady=8).pack(anchor="w")
        tk.Label(right, text="Sofa\nCoffee table\nTV + console\nBookshelf + books\nFloor lamp\nPlant\nMug / bottle / book / keys", fg="#d1d5db", bg="#1f2937", justify="left", font=("Segoe UI", 11), pady=6).pack(anchor="w")
        tk.Label(right, text="Green = observed\nYellow = predicted during occlusion\nCamera controls change the 3-D view\nObject controls move the selected target", fg="#9ca3af", bg="#1f2937", justify="left", font=("Segoe UI", 9), pady=16).pack(anchor="w")

    def start(self) -> None:
        target = self.target_var.get().strip().lower()
        if target not in ROOM_TARGETS:
            self.status_var.set("Use mug, bottle, book, or keys")
            return
        if self.worker and self.worker.is_alive():
            self.status_var.set("Already running - use Stop before changing target")
            return
        self.stop_event.clear()
        self.worker_error = None
        self.last_command = ""
        self.status_var.set(f"Starting room target: {target}")
        self.worker = threading.Thread(target=self._worker, args=(target,), daemon=True)
        self.worker.start()

    def stop(self) -> None:
        self.stop_event.set()
        self.status_var.set("Stopping room worker...")

    def reset(self) -> None:
        self._command("reset", "Tracker and camera reset")

    def _command(self, command: str, message: str) -> None:
        """Queue a command and show immediate feedback while the worker renders."""
        if not self.worker or not self.worker.is_alive():
            self.status_var.set("Start the room worker first")
            return
        self.commands.put(command)
        self.last_command = message
        self.status_var.set(message)

    def _worker(self, target: str) -> None:
        try:
            model = mujoco.MjModel.from_xml_string(ROOM_XML)
            data = mujoco.MjData(model)
            renderer = mujoco.Renderer(model, 540, 960)
            camera = mujoco.MjvCamera()
            camera.azimuth = 90.0
            camera.elevation = -20.0
            camera.distance = 5.5
            camera.lookat[:] = [0.0, 1.5, 1.0]
            mocap_id = int(model.body(target).mocapid[0])
            tracker = MultiObjectTracker(confirm_hits=3, dormant_timeout_s=2.0)
            target_id = None
            frame_index = 0
            hidden = False
            object_xy = ROOM_TARGETS[target].copy()
            initial_xy = ROOM_TARGETS[target].copy()
            drag_active = False
            last_wall = time.perf_counter()
            fps = 0.0
            self._put_status(f"Room camera tracking {target}")
            while not self.stop_event.is_set():
                try:
                    while True:
                        command = self.commands.get_nowait()
                        if isinstance(command, tuple):
                            action, pixel_x, pixel_y = command
                            if action == "drag_start":
                                point = _pixel_to_table(renderer.scene, pixel_x, pixel_y, 960, 540)
                                drag_active = point is not None and np.linalg.norm(point[:2] - object_xy) <= 0.42
                            elif action == "drag_move" and drag_active:
                                point = _pixel_to_table(renderer.scene, pixel_x, pixel_y, 960, 540)
                                if point is not None:
                                    object_xy[:] = point[:2]
                            elif action == "drag_end":
                                drag_active = False
                            continue
                        if command == "orbit_left": camera.azimuth -= 12.0
                        elif command == "orbit_right": camera.azimuth += 12.0
                        elif command == "zoom_in": camera.distance = max(2.5, camera.distance - 0.25)
                        elif command == "zoom_out": camera.distance = min(10.0, camera.distance + 0.25)
                        elif command == "pan_left": camera.lookat[0] -= 0.25
                        elif command == "pan_right": camera.lookat[0] += 0.25
                        elif command == "pan_forward": camera.lookat[1] += 0.25
                        elif command == "pan_back": camera.lookat[1] -= 0.25
                        elif command == "move_left": object_xy[0] -= 0.12
                        elif command == "move_right": object_xy[0] += 0.12
                        elif command == "move_forward": object_xy[1] += 0.12
                        elif command == "move_back": object_xy[1] -= 0.12
                        elif command == "hide": hidden = True
                        elif command == "show": hidden = False
                        elif command == "reset":
                            tracker.memory.reset(); tracker.filters.clear(); tracker.last_timestamp = None; target_id = None; hidden = False
                            camera.azimuth = 90.0; camera.elevation = -20.0; camera.distance = 5.5; camera.lookat[:] = [0.0, 1.5, 1.0]
                            object_xy = initial_xy.copy()
                            drag_active = False
                except queue.Empty:
                    pass

                # Keep the target on the coffee-table workspace while allowing
                # the user to move it interactively.
                object_xy[0] = float(np.clip(object_xy[0], -0.90, 0.90))
                object_xy[1] = float(np.clip(object_xy[1], 0.52, 1.42))
                xy = object_xy.copy()
                data.mocap_pos[mocap_id] = [float(xy[0]), float(xy[1]), 0.10 if hidden else 0.755]
                mujoco.mj_forward(model, data)
                renderer.update_scene(data, camera=camera)
                frame = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)
                detections = [] if hidden else [Detection(
                    timestamp=frame_index / 30.0, class_name=target, confidence=0.99,
                    bbox=(0.0, 0.0, 1.0, 1.0), contact_pixel=(0.0, 0.0),
                    world_position=xy.copy(), embedding=ROOM_EMBEDDINGS[target].copy(),
                )]
                start = time.perf_counter()
                objects = tracker.update(detections, frame_index / 30.0)
                latency_ms = (time.perf_counter() - start) * 1000.0
                if target_id is None:
                    recent = [o for o in objects if o.last_detection is not None]
                    if recent:
                        target_id = recent[-1].object_id
                record = tracker.memory.objects.get(target_id) if target_id is not None else None
                now = time.perf_counter()
                instant = 1.0 / max(now - last_wall, 1e-6)
                fps = instant if not fps else 0.9 * fps + 0.1 * instant
                last_wall = now
                cv2.putText(frame, "LIVING ROOM | MOVABLE CAMERA", (18, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (235, 242, 250), 2, cv2.LINE_AA)
                cv2.putText(frame, "MuJoCo room geometry -> ObjectHunter tracker", (18, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (175, 200, 220), 1, cv2.LINE_AA)
                cv2.putText(frame, "Mouse drag target | X/Y buttons move precisely", (18, 114), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 210, 100), 1, cv2.LINE_AA)
                if record is not None:
                    pos = record.last_reliable_position if record.lifecycle == Lifecycle.DORMANT and record.last_reliable_position is not None else record.position
                    cv2.putText(frame, f"TARGET {target}  #{record.object_id}  ({pos[0]:.2f}, {pos[1]:.2f}) m", (18, 88), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (100, 245, 130), 2, cv2.LINE_AA)
                self._put((frame, record, tracker, fps, latency_ms))
                frame_index += 1
                time.sleep(max(0.0, 1.0 / 30.0 - (time.perf_counter() - now)))
        except Exception as exc:
            self.worker_error = f"Room worker error: {type(exc).__name__}: {exc}"
            self._put_status(self.worker_error)

    def _put(self, value) -> None:
        try: self.latest.get_nowait()
        except queue.Empty: pass
        try: self.latest.put_nowait(value)
        except queue.Full: pass

    def _put_status(self, value: str) -> None:
        self.root.after(0, lambda: self.status_var.set(value))

    def _on_image_configure(self, _event=None) -> None:
        """Request a redraw using the panel's current size after a resize."""
        self.resize_pending = True

    def _image_event_pixel(self, event) -> tuple[float, float]:
        """Convert a Tk image-panel coordinate to the fixed renderer coordinate."""
        display_w, display_h = self.display_size
        panel_w = max(self.image_label.winfo_width(), display_w)
        panel_h = max(self.image_label.winfo_height(), display_h)
        offset_x = max(0.0, (panel_w - display_w) / 2.0)
        offset_y = max(0.0, (panel_h - display_h) / 2.0)
        return (
            (float(event.x) - offset_x) * 960.0 / display_w,
            (float(event.y) - offset_y) * 540.0 / display_h,
        )

    def _on_mouse_down(self, event) -> None:
        if not self.worker or not self.worker.is_alive():
            return
        self.dragging = True
        pixel = self._image_event_pixel(event)
        self.commands.put(("drag_start", *pixel))
        self.last_command = "Drag target on tabletop"
        self.status_var.set("Drag target on tabletop")

    def _on_mouse_drag(self, event) -> None:
        if not self.dragging or not self.worker or not self.worker.is_alive():
            return
        pixel = self._image_event_pixel(event)
        self.commands.put(("drag_move", *pixel))

    def _on_mouse_up(self, event) -> None:
        if not self.dragging:
            return
        self.dragging = False
        if self.worker and self.worker.is_alive():
            pixel = self._image_event_pixel(event)
            self.commands.put(("drag_end", *pixel))
        self.last_command = "Target drag complete"
        self.status_var.set("Target drag complete")

    def _fit_frame_to_panel(self, frame: np.ndarray) -> tuple[int, int]:
        """Return a 16:9 display size that fits the live Tk image panel."""
        frame_h, frame_w = frame.shape[:2]
        panel_w = self.image_label.winfo_width() - 12
        panel_h = self.image_label.winfo_height() - 12
        if panel_w <= 1 or panel_h <= 1:
            return frame_w, frame_h
        scale = min(panel_w / frame_w, panel_h / frame_h)
        return max(1, int(frame_w * scale)), max(1, int(frame_h * scale))

    def _refresh(self) -> None:
        received = False
        try:
            self.last_frame_data = self.latest.get_nowait()
            received = True
        except queue.Empty:
            pass

        if self.last_frame_data is not None and (received or self.resize_pending):
            frame, record, tracker, fps, latency = self.last_frame_data
            display_size = self._fit_frame_to_panel(frame)
            self.display_size = display_size
            view = cv2.resize(frame, display_size, interpolation=cv2.INTER_AREA)
            image = cv2.cvtColor(view, cv2.COLOR_BGR2RGB)
            self.image = ImageTk.PhotoImage(Image.fromarray(image))
            self.image_label.configure(image=self.image)
            self.resize_pending = False
            if record is None:
                self.location_var.set("Waiting for target")
                self.lifecycle_var.set("NOT FOUND")
            else:
                pos = record.last_reliable_position if record.lifecycle == Lifecycle.DORMANT and record.last_reliable_position is not None else record.position
                label = "LAST KNOWN" if record.lifecycle == Lifecycle.DORMANT else record.lifecycle.value
                self.location_var.set(f"({pos[0]:.3f}, {pos[1]:.3f}) m")
                self.lifecycle_var.set(f"#{record.object_id} {record.class_name} - {label}")
            self.metrics_var.set(f"FPS {fps:.1f}   Latency {latency:.2f} ms   Re-ID {tracker.memory.total_reidentifications}")
            if self.worker_error:
                self.status_var.set(self.worker_error)
            elif self.last_command:
                self.status_var.set(f"Running - {self.last_command}")
            else:
                self.status_var.set("Room simulation running")
        else:
            if self.worker_error:
                self.status_var.set(self.worker_error)
            elif self.worker and not self.worker.is_alive() and self.stop_event.is_set():
                self.status_var.set("Stopped")
        self.root.after(40, self._refresh)

    def close(self) -> None:
        self.stop_event.set()
        self.root.destroy()


if __name__ == "__main__":
    LivingRoomLab().root.mainloop()
