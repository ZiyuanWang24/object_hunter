"""Evaluate the real ObjectHunter perception pipeline on MuJoCo frames.

The simulator supplies ground-truth object classes, image boxes/contact points,
and tabletop positions.  The benchmark runs YOLO (and DINOv2 when enabled) on
the rendered video, then compares the outputs against that ground truth.

This is a domain-gap benchmark: the simulator is not used to manufacture
detections.  A low score is useful evidence that the pretrained detector does
not recognize the rendered assets reliably.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from objecthunter.detector import YOLOSegDetector
from objecthunter.embedder import DINOv2Embedder, NullEmbedder
from objecthunter.geometry import HomographyCalibrator
from objecthunter.pipeline import PerceptionPipeline
from objecthunter.tracker import MultiObjectTracker
from objecthunter.association import bbox_iou
from objecthunter.types import Detection


def load_records(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def build_simulator_calibration(records: list[dict], image_size: tuple[int, int]) -> HomographyCalibrator:
    """Build an evaluation-only homography from the first complete frame.

    In a physical experiment these points must come from the calibration
    procedure.  Here the simulator provides them so localization error can be
    measured without manually calibrating a virtual camera.
    """
    for record in records:
        points = [
            (item["contact_pixel"], item["world_position"])
            for item in record["objects"]
            if item.get("contact_pixel") is not None and item.get("world_position") is not None
        ]
        if len(points) >= 4:
            image, world = zip(*points)
            return HomographyCalibrator.from_points(image, world, image_size=image_size)
    raise RuntimeError("Ground truth does not contain four calibration correspondences")


def match_frame(detections, truth_objects: list[dict], iou_threshold: float):
    """Greedily match same-class detections to ground truth by descending IoU."""
    pairs = []
    for di, detection in enumerate(detections):
        for gi, truth in enumerate(truth_objects):
            if detection.class_name.lower() != truth["class_name"].lower():
                continue
            pairs.append((bbox_iou(detection.bbox, truth["bbox"]), di, gi))
    pairs.sort(reverse=True)
    used_detections, used_truth = set(), set()
    matches = []
    for iou, di, gi in pairs:
        if iou < iou_threshold or di in used_detections or gi in used_truth:
            continue
        used_detections.add(di)
        used_truth.add(gi)
        matches.append((di, gi, float(iou)))
    return matches, used_detections, used_truth


def draw_comparison(frame, detections, truth_objects, matches):
    image = frame.copy()
    matched_detection_indices = {di for di, _, _ in matches}
    for truth in truth_objects:
        x1, y1, x2, y2 = map(int, truth["bbox"])
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 70, 255), 2)
        cv2.putText(image, f"GT {truth['class_name']}", (x1, max(16, y1 - 7)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 70, 255), 1, cv2.LINE_AA)
    for index, detection in enumerate(detections):
        x1, y1, x2, y2 = map(int, detection.bbox)
        color = (50, 220, 50) if index in matched_detection_indices else (0, 220, 220)
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        cv2.putText(image, f"NN {detection.class_name} {detection.confidence:.2f}", (x1, min(image.shape[0] - 5, y2 + 16)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    cv2.putText(image, "RED=simulator ground truth  GREEN=matched neural detection  YELLOW=unmatched detection", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 240, 240), 1, cv2.LINE_AA)
    return image


def oracle_tracker_validation(records: list[dict], dormant_timeout: float) -> dict[str, float | int | None]:
    """Run the same tracker with simulator observations instead of YOLO output.

    This separates tracker/memory performance from the neural detector's
    sim-to-real/domain-gap performance.
    """
    tracker = MultiObjectTracker(confirm_hits=3, dormant_timeout_s=dormant_timeout)
    position_errors: list[float] = []
    previous_ids: dict[str, int] = {}
    id_switches = 0
    observed_instances = 0
    visible_instances = 0
    for record in records:
        detections = []
        for item in record.get("objects", []):
            detections.append(Detection(
                timestamp=record["timestamp"],
                class_name=item["class_name"],
                confidence=float(item.get("confidence", 1.0)),
                bbox=tuple(item["bbox"]),
                contact_pixel=tuple(item["contact_pixel"]),
                world_position=np.asarray(item["world_position"], dtype=float),
                embedding=np.asarray(item["embedding"], dtype=float),
            ))
        objects = tracker.update(detections, record["timestamp"])
        visible_instances += len(detections)
        for detection in detections:
            observed_instances += 1
            track = next((obj for obj in objects if obj.last_detection is detection), None)
            if track is None:
                continue
            name = detection.class_name.lower()
            position_errors.append(float(np.linalg.norm(track.position - detection.world_position)))
            if name in previous_ids and previous_ids[name] != track.object_id:
                id_switches += 1
            previous_ids[name] = track.object_id
    return {
        "visible_ground_truth_instances": visible_instances,
        "tracker_observations": observed_instances,
        "position_rmse_m": float(np.sqrt(np.mean(np.square(position_errors)))) if position_errors else None,
        "id_switches": id_switches,
        "reidentification_events": tracker.memory.total_reidentifications,
        "persistent_objects": len(tracker.memory.objects),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run real YOLO/DINO perception on MuJoCo video and compare to ground truth")
    parser.add_argument("--video", default="assets/mujoco_scene.mp4")
    parser.add_argument("--ground-truth", default="assets/mujoco_ground_truth.jsonl")
    parser.add_argument("--model", default="yolo11n-seg.pt")
    parser.add_argument("--embedder-model", default="models/dinov2-small")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--confidence", type=float, default=0.35)
    parser.add_argument("--iou-threshold", type=float, default=0.30)
    parser.add_argument("--max-frames", type=int, default=0, help="0 means all frames")
    parser.add_argument("--no-dino", action="store_true", help="Run detector and tracker without DINOv2 embeddings")
    parser.add_argument("--dormant-timeout", type=float, default=1.0)
    parser.add_argument("--output", default="outputs/neural_simulation_evaluation.json")
    parser.add_argument("--csv-output", default="outputs/neural_simulation_per_class.csv")
    parser.add_argument("--annotated", default="outputs/neural_simulation_overlay.mp4")
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()

    video_path, truth_path = Path(args.video), Path(args.ground_truth)
    if not video_path.exists():
        raise FileNotFoundError(f"Simulation video not found: {video_path}")
    if not truth_path.exists():
        raise FileNotFoundError(f"Ground-truth file not found: {truth_path}")

    records = load_records(truth_path)
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open simulation video: {video_path}")
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)) or 960
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 540
    fps = float(capture.get(cv2.CAP_PROP_FPS)) or 30.0

    print(f"Loading YOLO detector on {args.device}...")
    detector = YOLOSegDetector(args.model, args.confidence, 0.45, 640, args.device, None)
    embedder_name = "disabled"
    if args.no_dino:
        embedder = NullEmbedder()
    else:
        try:
            embedder = DINOv2Embedder(args.embedder_model, args.device)
            embedder_name = "dinov2"
        except RuntimeError as exc:
            print(f"Warning: DINOv2 unavailable; using NullEmbedder: {exc}")
            embedder = NullEmbedder()
            embedder_name = "null_fallback"

    geometry = build_simulator_calibration(records, (width, height))
    tracker = MultiObjectTracker(confirm_hits=3, dormant_timeout_s=args.dormant_timeout)
    pipeline = PerceptionPipeline(detector, tracker, geometry, embedder, embedding_refresh=8)

    classes: dict[str, dict[str, float]] = {}
    total_gt = total_pred = total_matches = 0
    iou_sum = 0.0
    position_squared_errors: list[float] = []
    frame_latencies: list[float] = []
    previous_ids: dict[str, int] = {}
    id_switches = 0
    frames = 0
    writer = None
    if not args.no_video:
        Path(args.annotated).parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(args.annotated, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
        if not writer.isOpened():
            raise RuntimeError(f"Could not create annotated output: {args.annotated}")

    try:
        while frames < len(records) and (not args.max_frames or frames < args.max_frames):
            ok, frame = capture.read()
            if not ok:
                break
            truth_objects = records[frames].get("objects", [])
            start = time.perf_counter()
            detections, objects = pipeline.process(frame, records[frames]["timestamp"])
            frame_latencies.append((time.perf_counter() - start) * 1000.0)
            matches, matched_detections, matched_truth = match_frame(detections, truth_objects, args.iou_threshold)

            total_gt += len(truth_objects)
            total_pred += len(detections)
            total_matches += len(matches)
            for di, gi, iou in matches:
                iou_sum += iou
                truth = truth_objects[gi]
                name = truth["class_name"].lower()
                item = classes.setdefault(name, {"ground_truth": 0, "predicted": 0, "matched": 0, "iou_sum": 0.0, "position_squared_error_sum": 0.0, "position_matches": 0})
                item["matched"] += 1
                item["iou_sum"] += iou
                if detections[di].world_position is not None:
                    error = float(np.linalg.norm(np.asarray(detections[di].world_position) - np.asarray(truth["world_position"])))
                    position_squared_errors.append(error * error)
                    item["position_squared_error_sum"] += error * error
                    item["position_matches"] += 1
                # The tracker stores the matched detection object on its record.
                track = next((obj for obj in objects if obj.last_detection is detections[di]), None)
                if track is not None:
                    if name in previous_ids and previous_ids[name] != track.object_id:
                        id_switches += 1
                    previous_ids[name] = track.object_id
            for truth in truth_objects:
                classes.setdefault(truth["class_name"].lower(), {"ground_truth": 0, "predicted": 0, "matched": 0, "iou_sum": 0.0, "position_squared_error_sum": 0.0, "position_matches": 0})["ground_truth"] += 1
            for detection in detections:
                classes.setdefault(detection.class_name.lower(), {"ground_truth": 0, "predicted": 0, "matched": 0, "iou_sum": 0.0, "position_squared_error_sum": 0.0, "position_matches": 0})["predicted"] += 1

            if writer is not None:
                writer.write(draw_comparison(frame, detections, truth_objects, matches))
            frames += 1
    finally:
        capture.release()
        if writer is not None:
            writer.release()

    result_classes = {}
    for name, item in sorted(classes.items()):
        gt_count = item["ground_truth"]
        pred_count = item["predicted"]
        matched = item["matched"]
        result_classes[name] = {
            "ground_truth": gt_count,
            "predicted": pred_count,
            "matched": matched,
            "precision": matched / pred_count if pred_count else 0.0,
            "recall": matched / gt_count if gt_count else 0.0,
            "mean_box_iou": item["iou_sum"] / matched if matched else 0.0,
            "world_position_rmse_m": float(np.sqrt(item["position_squared_error_sum"] / item["position_matches"])) if item["position_matches"] else None,
        }

    elapsed_seconds = sum(frame_latencies) / 1000.0
    metrics = {
        "frames_processed": frames,
        "ground_truth_instances": total_gt,
        "predicted_instances": total_pred,
        "matched_instances": total_matches,
        "precision": total_matches / total_pred if total_pred else 0.0,
        "recall": total_matches / total_gt if total_gt else 0.0,
        "mean_box_iou": iou_sum / total_matches if total_matches else 0.0,
        "world_position_rmse_m": float(np.sqrt(np.mean(position_squared_errors))) if position_squared_errors else None,
        "id_switches_on_matched_observations": id_switches,
        "reidentification_events": tracker.memory.total_reidentifications,
        "mean_pipeline_latency_ms": float(np.mean(frame_latencies)) if frame_latencies else None,
        "p95_pipeline_latency_ms": float(np.percentile(frame_latencies, 95)) if frame_latencies else None,
        "measured_pipeline_fps": frames / elapsed_seconds if elapsed_seconds else 0.0,
    }
    output = {
        "benchmark": "objecthunter_neural_perception_on_mujoco_ground_truth",
        "video": str(video_path),
        "ground_truth": str(truth_path),
        "detector": {"model": args.model, "device": args.device, "confidence": args.confidence},
        "appearance_encoder": embedder_name,
        "matching_iou_threshold": args.iou_threshold,
        "calibration": {"source": "simulator correspondences for evaluation only", "fit_rms_m": geometry.rms_error},
        "metrics": metrics,
        "per_class": result_classes,
        "oracle_tracker_baseline": oracle_tracker_validation(records[:frames], args.dormant_timeout),
        "interpretation": "These metrics measure pretrained neural perception on rendered simulator images; they do not replace a real-camera evaluation.",
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    csv_path = Path(args.csv_output)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        fields = ["class_name", "ground_truth", "predicted", "matched", "precision", "recall", "mean_box_iou", "world_position_rmse_m"]
        writer_csv = csv.DictWriter(handle, fieldnames=fields)
        writer_csv.writeheader()
        for name, values in result_classes.items():
            writer_csv.writerow({"class_name": name, **values})
    print(json.dumps(output, indent=2))
    print(f"Saved: {output_path}")
    print(f"Saved: {csv_path}")
    if writer is not None:
        print(f"Saved: {args.annotated}")


if __name__ == "__main__":
    main()
