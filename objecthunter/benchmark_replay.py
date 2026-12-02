"""Interactive RGB-only benchmark replay for the browser dashboard.

This module deliberately keeps replay separate from the live camera worker. It
loads one local YCBMultiTrack sequence, runs the selected tracker on demand,
and renders the detector, tracker, and ground-truth boxes into a demo frame.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import cv2
import numpy as np

from .benchmark_runtime import BoxMOTRunner, ObjectHunterRunner, build_dino_embedder, build_yolo_detector, read_bgr
from .benchmarking import detection_metrics, greedy_match, tracking_metrics


def _find_sequences(root: Path) -> list[Path]:
    if (root / "rgb").is_dir() and (root / "masks").is_dir():
        return [root]
    return sorted(
        candidate.parent
        for candidate in root.rglob("rgb")
        if (candidate.parent / "masks").is_dir()
    )


def _numeric_images(directory: Path) -> list[Path]:
    return sorted(
        [p for p in directory.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}],
        key=lambda p: int(p.stem) if p.stem.isdigit() else p.stem,
    )


def _mask_bbox(mask: np.ndarray | None):
    if mask is None:
        return None
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return None
    return float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)


def _read_mask(path: Path) -> np.ndarray | None:
    if not path.exists():
        return None
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    return image > 0 if image is not None else None


def _label_array(sequence: Path, folder: str, object_name: str, count: int) -> np.ndarray:
    filename = "is_mask_visible.npy" if folder == "is_mask_visible" else "is_obj_in_image.npy"
    folders = [folder]
    if folder == "is_obj_in_image":
        folders.insert(0, "is_obj_in_image_labels")
    path = next(
        (
            sequence / candidate / object_name / filename
            for candidate in folders
            if (sequence / candidate / object_name / filename).exists()
        ),
        sequence / folder / object_name / filename,
    )
    return np.asarray(np.load(path), dtype=bool) if path.exists() else np.ones(count, dtype=bool)


def _truth_for_frame(sequence: Path, image_name: str, frame_index: int, object_dirs, labels) -> list[dict]:
    truth = []
    for object_dir in object_dirs:
        name = object_dir.name
        visible_labels, in_image_labels = labels[name]
        visible = bool(visible_labels[min(frame_index, len(visible_labels) - 1)]) if len(visible_labels) else False
        in_image = bool(in_image_labels[min(frame_index, len(in_image_labels) - 1)]) if len(in_image_labels) else visible
        mask = _read_mask(object_dir / image_name)
        bbox = _mask_bbox(mask)
        truth.append({
            "track_id": name,
            "class_name": "object",
            "visible": bool(visible and bbox is not None),
            "in_image": in_image,
            "bbox": bbox,
            "center": ((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2) if bbox else None,
            "mask": mask,
        })
    return truth


def _draw_box(image, bbox, color, label, thickness=2):
    x1, y1, x2, y2 = map(int, bbox)
    cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)
    if label:
        cv2.putText(image, label, (x1, max(20, y1 - 7)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 2, cv2.LINE_AA)


class BenchmarkReplay:
    """Stateful, pauseable replay worker used by the web dashboard."""

    def __init__(self, project_root: Path, model: str = "yolo11n-seg.pt", device: str = "auto", embedder_model: str = "models/dinov2-small"):
        self.project_root = project_root
        self.data_root = project_root / "data"
        self.model = str((project_root / model) if not Path(model).is_absolute() else Path(model))
        self.device = device
        embedder_path = Path(embedder_model)
        self.embedder_model = str((project_root / embedder_path) if not embedder_path.is_absolute() else embedder_path)
        self.lock = threading.Lock()
        self.frame_jpeg: bytes | None = None
        self.frame_sequence = 0
        self.stop_event = threading.Event()
        self.play_event = threading.Event()
        self.step_event = threading.Event()
        self.worker: threading.Thread | None = None
        self._reset_runtime()

    def catalog(self):
        datasets = []
        if self.data_root.exists():
            for candidate in sorted(self.data_root.iterdir()):
                sequences = _find_sequences(candidate) if candidate.is_dir() else []
                if not sequences:
                    continue
                datasets.append({
                    "id": candidate.name,
                    "label": candidate.name,
                    "sequences": [
                        {"id": str(sequence.relative_to(candidate)).replace("\\", "/"), "label": sequence.name, "frames": len(_numeric_images(sequence / "rgb"))}
                        for sequence in sequences
                    ],
                })
        return datasets

    def _reset_runtime(self):
        self.state = {
            "status": "Choose a dataset and sequence",
            "dataset": None,
            "sequence": None,
            "tracker": "objecthunter",
            "oracle": False,
            "frame_index": 0,
            "total_frames": 0,
            "playing": False,
            "metrics": {
                "precision": 0.0,
                "recall": 0.0,
                "f1": 0.0,
                "cumulative_precision": 0.0,
                "cumulative_recall": 0.0,
                "cumulative_f1": 0.0,
                "idf1": 0.0,
                "id_switches": 0,
                "processing_fps": 0.0,
                "frame_latency_ms": 0.0,
                "inference_latency_ms": 0.0,
                "render_latency_ms": 0.0,
                "matched": 0,
                "false_detections": 0,
                "missed_ground_truth": 0,
                "idtp": 0,
                "idfp": 0,
                "idfn": 0,
            },
            "detections": 0,
            "tracks": 0,
            "visible_ground_truth": 0,
        }
        self.frame_jpeg = None
        # Keep this monotonic across load/restart operations.  The MJPEG
        # handler keeps a per-connection last-seen sequence; resetting this
        # value to zero would make an existing browser stream ignore every
        # frame produced after Reset replay.

    def get_state(self):
        with self.lock:
            return dict(self.state, metrics=dict(self.state["metrics"]))

    def get_image(self):
        with self.lock:
            return self.frame_jpeg

    def get_stream_image(self, last_sequence: int):
        with self.lock:
            if self.frame_jpeg is None or self.frame_sequence <= last_sequence:
                return None
            return self.frame_sequence, self.frame_jpeg

    def load(self, dataset_id: str, sequence_id: str, tracker: str = "objecthunter", oracle: bool = False):
        dataset = self.data_root / dataset_id
        sequence = dataset / Path(sequence_id)
        if not dataset.is_dir() or not (sequence / "rgb").is_dir() or not (sequence / "masks").is_dir():
            raise ValueError("Dataset or sequence is not available under the project's data folder")
        if tracker not in {"objecthunter", "bytetrack", "botsort"}:
            raise ValueError("Unsupported tracker")
        old_worker = self.worker
        old_stop_event = self.stop_event
        old_play_event = self.play_event
        old_step_event = self.step_event
        if old_worker and old_worker.is_alive():
            old_stop_event.set()
            old_play_event.set()
            old_step_event.set()
            old_worker.join(timeout=5.0)
            if old_worker.is_alive():
                raise RuntimeError("Previous replay is still stopping; wait a moment and retry")
        new_stop_event = threading.Event()
        new_play_event = threading.Event()
        new_step_event = threading.Event()
        self.stop_event = new_stop_event
        self.play_event = new_play_event
        self.step_event = new_step_event
        with self.lock:
            self._reset_runtime()
            self.state.update({
                "status": "Loading replay",
                "dataset": dataset_id,
                "sequence": sequence_id,
                "tracker": tracker,
                "oracle": bool(oracle),
                "total_frames": len(_numeric_images(sequence / "rgb")),
            })
        self.worker = threading.Thread(
            target=self._worker,
            args=(sequence, tracker, bool(oracle), new_stop_event, new_play_event, new_step_event),
            daemon=True,
        )
        self.worker.start()

    def control(self, action: str):
        if action in {"play", "restart"}:
            with self.lock:
                replay_config = (
                    self.state.get("dataset"),
                    self.state.get("sequence"),
                    self.state.get("tracker", "objecthunter"),
                    bool(self.state.get("oracle", False)),
                )
                replay_complete = self.state["status"] == "Replay complete"
            if not replay_config[0] or not replay_config[1]:
                raise ValueError("Load a replay before using this control")
            if action == "restart" or replay_complete:
                self.load(*replay_config)
            if action == "restart":
                # Render the first frame while remaining paused.  This makes
                # Reset replay visibly return to frame 0 instead of leaving
                # the last completed frame on screen until Play is pressed.
                self.step_event.set()
                with self.lock:
                    self.state["playing"] = False
                    self.state["status"] = "Ready — press Play or Step"
                return
            # A completed replay has exhausted its worker's frame loop.  The
            # old play event belongs to that finished worker, so setting it
            # again cannot advance anything.  Recreate the current replay and
            # start it from frame zero when Play is pressed after completion.
            self.play_event.set()
            with self.lock:
                self.state["playing"] = True
                self.state["status"] = "Playing"
        elif action == "pause":
            self.play_event.clear()
            with self.lock:
                self.state["playing"] = False
                self.state["status"] = "Paused"
        elif action == "step":
            self.play_event.clear()
            with self.lock:
                self.state["playing"] = False
            self.step_event.set()
        elif action == "stop":
            self.stop_event.set()
            self.play_event.set()
            with self.lock:
                self.state["playing"] = False
        else:
            raise ValueError("Unknown replay action")

    def _worker(self, sequence: Path, tracker_name: str, oracle: bool, stop_event, play_event, step_event):
        try:
            images = _numeric_images(sequence / "rgb")
            object_dirs = sorted(path for path in (sequence / "masks").iterdir() if path.is_dir())
            labels = {
                path.name: (
                    _label_array(sequence, "is_mask_visible", path.name, len(images)),
                    _label_array(sequence, "is_obj_in_image", path.name, len(images)),
                )
                for path in object_dirs
            }
            if oracle:
                runner = ObjectHunterRunner(
                    tracker_kwargs={"confirm_hits": 1, "new_track_confirm_hits": 3, "dormant_timeout_s": 1.0, "process_noise": 500.0, "measurement_noise": 16.0, "mahalanobis_gate": 1000.0},
                    observed_only=False,
                )
                detector = None
            elif tracker_name == "objecthunter":
                detector = build_yolo_detector(self.model, self.device, 0.80)
                try:
                    embedder = build_dino_embedder(self.embedder_model, self.device, disabled=False)
                except (ImportError, RuntimeError) as exc:
                    embedder = None
                    with self.lock:
                        self.state["status"] = f"DINO appearance unavailable; using motion association ({exc})"
                model_names = getattr(detector.model, "names", {})
                if isinstance(model_names, dict):
                    model_names = model_names.values()
                target_class = sequence.name.lower() if sequence.name.lower() in {str(name).lower() for name in model_names} else None
                runner = ObjectHunterRunner(
                    detector=detector,
                    embedder=embedder,
                    target_class=target_class,
                    observed_only=False,
                    tracker_kwargs={"confirm_hits": 1, "new_track_confirm_hits": 3, "dormant_timeout_s": 1.0, "process_noise": 500.0, "measurement_noise": 16.0, "mahalanobis_gate": 1000.0},
                )
            else:
                runner = BoxMOTRunner(tracker_name)
                detector = build_yolo_detector(self.model, self.device, 0.80)
            with self.lock:
                self.state["status"] = "Ready — press Play or Step"

            cumulative_gt = 0
            cumulative_pred = 0
            cumulative_matched = 0
            tracking_history = []

            for frame_index, image_path in enumerate(images):
                if stop_event.is_set():
                    break
                while not play_event.is_set() and not step_event.wait(.1):
                    if stop_event.is_set():
                        return
                step_event.clear()
                frame_started = time.perf_counter()
                frame = read_bgr(image_path)
                truth = _truth_for_frame(sequence, image_path.name, frame_index, object_dirs, labels)
                inference_started = time.perf_counter()
                if oracle:
                    from .types import Detection
                    detections = [
                        Detection(timestamp=frame_index / 30.0, class_name="object", confidence=1.0, bbox=tuple(item["bbox"]), mask=item["mask"], world_position=np.asarray(item["center"], dtype=float))
                        for item in truth if item["visible"] and item["bbox"] is not None
                    ]
                else:
                    detections = detector.detect(frame, frame_index / 30.0)
                raw_predictions, tracks = runner.update(frame, frame_index / 30.0, detections)
                inference_latency_ms = (time.perf_counter() - inference_started) * 1000.0
                visible_truth = [item for item in truth if item["visible"] and item["bbox"] is not None]
                metrics = detection_metrics([(raw_predictions, visible_truth)])
                matches, _, _ = greedy_match(raw_predictions, visible_truth, 0.5)
                cumulative_gt += len(visible_truth)
                cumulative_pred += len(raw_predictions)
                cumulative_matched += len(matches)
                cumulative_precision = cumulative_matched / cumulative_pred if cumulative_pred else 0.0
                cumulative_recall = cumulative_matched / cumulative_gt if cumulative_gt else 0.0
                cumulative_f1 = (2 * cumulative_precision * cumulative_recall / (cumulative_precision + cumulative_recall)) if cumulative_precision + cumulative_recall else 0.0
                tracking_truth = [
                    {key: item[key] for key in ("track_id", "class_name", "visible", "bbox", "center")}
                    for item in truth
                ]
                # Score every emitted tracker prediction, including occluded
                # predictions, so the dashboard uses the same honest semantics
                # as the standalone benchmark runner.
                tracking_history.append((tracks, tracking_truth))
                running_tracking = tracking_metrics(tracking_history, 0.5) if frame_index % 5 == 0 else None
                render_started = time.perf_counter()
                display = self._render(frame, raw_predictions, tracks, truth, frame_index, len(images), tracker_name, oracle)
                render_latency_ms = (time.perf_counter() - render_started) * 1000.0
                ok, encoded = cv2.imencode(".jpg", display, [int(cv2.IMWRITE_JPEG_QUALITY), 86])
                if ok:
                    frame_latency_ms = (time.perf_counter() - frame_started) * 1000.0
                    with self.lock:
                        previous_tracking = dict(self.state["metrics"])
                    tracking_metrics_value = running_tracking or previous_tracking
                    with self.lock:
                        self.frame_jpeg = encoded.tobytes()
                        self.frame_sequence += 1
                        self.state.update({
                            "status": "Playing" if play_event.is_set() else "Paused",
                            "frame_index": frame_index,
                            "detections": len(raw_predictions),
                            "tracks": len(tracks),
                            "visible_ground_truth": len(visible_truth),
                            "metrics": {
                                "precision": metrics["precision"],
                                "recall": metrics["recall"],
                                "f1": metrics["f1"],
                                "cumulative_precision": cumulative_precision,
                                "cumulative_recall": cumulative_recall,
                                "cumulative_f1": cumulative_f1,
                                "idf1": tracking_metrics_value.get("idf1"),
                                "id_switches": tracking_metrics_value.get("id_switches", 0),
                                "processing_fps": 1000.0 / max(1.0, frame_latency_ms),
                                "frame_latency_ms": frame_latency_ms,
                                "inference_latency_ms": inference_latency_ms,
                                "render_latency_ms": render_latency_ms,
                                "matched": len(matches),
                                "false_detections": max(0, len(raw_predictions) - len(matches)),
                                "missed_ground_truth": max(0, len(visible_truth) - len(matches)),
                                "idtp": tracking_metrics_value.get("idtp", 0),
                                "idfp": tracking_metrics_value.get("idfp", 0),
                                "idfn": tracking_metrics_value.get("idfn", 0),
                            },
                        })
            with self.lock:
                self.state["status"] = "Replay complete"
                self.state["playing"] = False
        except Exception as exc:
            with self.lock:
                self.state["status"] = f"Replay error: {exc}"
                self.state["playing"] = False

    @staticmethod
    def _render(frame, detections, tracks, truth, frame_index, total, tracker_name, oracle):
        view = frame.copy()
        # Ground truth is magenta; detector output is orange; tracker output is green.
        for item in truth:
            if item.get("visible") and item.get("bbox") is not None:
                _draw_box(view, item["bbox"], (220, 60, 220), f"GT {item['track_id']}", 2)
        for item in detections:
            _draw_box(view, item["bbox"], (0, 165, 255), f"DET {item.get('confidence', 0):.2f}", 2)
        for item in tracks:
            lifecycle = item.get("lifecycle", "TRACKED")
            color = (0, 220, 255) if lifecycle == "OCCLUDED" else (60, 220, 60)
            _draw_box(view, item["bbox"], color, f"ID {item.get('track_id', '?')} {lifecycle}", 3)
        panel = np.zeros((76, view.shape[1], 3), dtype=np.uint8)
        panel[:] = (17, 24, 39)
        title = f"YCBMultiTrack  |  {tracker_name}{' + oracle detections' if oracle else ' + YOLO'}  |  frame {frame_index + 1}/{total}"
        cv2.putText(panel, title, (16, 28), cv2.FONT_HERSHEY_SIMPLEX, .62, (245, 245, 245), 2, cv2.LINE_AA)
        cv2.putText(panel, "MAGENTA GT   ORANGE DETECTION   GREEN TRACK   CYAN OCCLUDED", (16, 56), cv2.FONT_HERSHEY_SIMPLEX, .48, (180, 190, 205), 1, cv2.LINE_AA)
        return np.vstack([panel, view])
