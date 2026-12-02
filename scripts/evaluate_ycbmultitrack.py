"""Evaluate RGB-only ObjectHunter tracking on YCBMultiTrack.

The real split is RGB-D, but this runner intentionally reads only ``rgb/``.
Depth and 6-D pose are never passed to the tracker. Ground-truth masks and
visibility labels are used only after inference for scoring.

Examples:
    python scripts/evaluate_ycbmultitrack.py --dataset-root data/YCBMultiTrack-Real --max-frames 300
    python scripts/evaluate_ycbmultitrack.py --dataset-root data/YCBMultiTrack-Real --oracle --tracker objecthunter
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from objecthunter.benchmark_runtime import (
    BoxMOTRunner,
    ObjectHunterRunner,
    build_dino_embedder,
    build_yolo_detector,
    read_bgr,
)
from objecthunter.benchmarking import detection_metrics, mask_bbox, tracking_metrics
from objecthunter.types import Detection


def find_sequences(root: Path) -> list[Path]:
    if (root / "rgb").is_dir() and (root / "masks").is_dir():
        return [root]
    sequences = []
    for candidate in sorted(root.rglob("rgb")):
        parent = candidate.parent
        if (parent / "masks").is_dir():
            sequences.append(parent)
    return sequences


def numeric_images(directory: Path) -> list[Path]:
    return sorted(
        [path for path in directory.iterdir() if path.suffix.lower() in {".png", ".jpg", ".jpeg"}],
        key=lambda path: int(path.stem) if path.stem.isdigit() else path.stem,
    )


def read_binary_mask(path: Path) -> np.ndarray | None:
    if not path.exists():
        return None
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    return mask > 0 if mask is not None else None


def _label_array(sequence: Path, folder: str, object_name: str, count: int) -> np.ndarray:
    filename = "is_mask_visible.npy" if folder == "is_mask_visible" else "is_obj_in_image.npy"
    folder_candidates = [folder]
    if folder == "is_obj_in_image":
        folder_candidates.insert(0, "is_obj_in_image_labels")
    path = next(
        (sequence / candidate / object_name / filename for candidate in folder_candidates
         if (sequence / candidate / object_name / filename).exists()),
        sequence / folder / object_name / filename,
    )
    if path.exists():
        return np.asarray(np.load(path), dtype=bool)
    return np.ones(count, dtype=bool)


def sequence_frames(sequence: Path):
    rgb_paths = numeric_images(sequence / "rgb")
    object_dirs = sorted(path for path in (sequence / "masks").iterdir() if path.is_dir())
    labels = {
        path.name: (
            _label_array(sequence, "is_mask_visible", path.name, len(rgb_paths)),
            _label_array(sequence, "is_obj_in_image", path.name, len(rgb_paths)),
        )
        for path in object_dirs
    }
    for frame_index, rgb_path in enumerate(rgb_paths):
        truth = []
        for object_dir in object_dirs:
            name = object_dir.name
            visible_labels, in_image_labels = labels[name]
            visible = bool(visible_labels[min(frame_index, len(visible_labels) - 1)]) if len(visible_labels) else False
            in_image = bool(in_image_labels[min(frame_index, len(in_image_labels) - 1)]) if len(in_image_labels) else visible
            mask = read_binary_mask(object_dir / rgb_path.name)
            bbox = mask_bbox(mask) if mask is not None else None
            truth.append(
                {
                    "track_id": name,
                    "class_name": "object",
                    "visible": bool(visible and bbox is not None),
                    "in_image": in_image,
                    "bbox": bbox,
                    "center": ((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2) if bbox else None,
                    "mask": mask,
                }
            )
        yield frame_index, rgb_path, truth


def oracle_detections(truth: list[dict], timestamp: float) -> list[Detection]:
    detections = []
    for item in truth:
        if not item.get("visible") or item.get("bbox") is None:
            continue
        detections.append(
            Detection(
                timestamp=timestamp,
                class_name="object",
                confidence=1.0,
                bbox=tuple(item["bbox"]),
                mask=item.get("mask"),
                world_position=np.asarray(item["center"], dtype=float),
            )
        )
    return detections


def visible_truth(truth: list[dict]) -> list[dict]:
    return [item for item in truth if item.get("visible") and item.get("bbox") is not None]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", required=True, help="YCBMultiTrack-Real directory or its parent")
    parser.add_argument("--tracker", choices=["objecthunter", "bytetrack", "botsort"], default="objecthunter")
    parser.add_argument("--model", default="yolo11n-seg.pt")
    parser.add_argument("--embedder-model", default="models/dinov2-small")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--confidence", type=float, default=0.35)
    parser.add_argument("--no-dino", action="store_true")
    parser.add_argument("--oracle", action="store_true", help="Use visible GT masks as detector input")
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    parser.add_argument("--dormant-timeout", type=float, default=1.0)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--embedding-refresh", type=int, default=3, help="Recompute DINO embeddings every N frames")
    parser.add_argument("--dino-batch-size", type=int, default=32, help="Batch size for DINO crops across consecutive frames")
    parser.add_argument(
        "--target-class",
        help="Only track this detector class (recommended for a fine-tuned YCB model)",
    )
    parser.add_argument(
        "--observed-only",
        action="store_true",
        help="Score tracks observed by a detector on the current frame, excluding stale predictions",
    )
    parser.add_argument(
        "--single-target",
        action="store_true",
        help="Keep only the highest-confidence detection for the selected class per frame",
    )
    parser.add_argument("--output", default="outputs/benchmarks/ycbmultitrack_metrics.json")
    args = parser.parse_args()

    root = Path(args.dataset_root)
    sequences = find_sequences(root)
    if not sequences:
        raise FileNotFoundError(f"No YCBMultiTrack sequences found below {root}")

    detector = None if args.oracle else build_yolo_detector(args.model, args.device, args.confidence)
    embedder = None
    if args.tracker == "objecthunter" and not args.no_dino:
        try:
            embedder = build_dino_embedder(args.embedder_model, args.device, disabled=False)
        except (ImportError, RuntimeError) as exc:
            print(f"Warning: DINOv2 unavailable; continuing without appearance embeddings: {exc}")
    tracking_frames = []
    detection_frames = []
    processed = 0
    sequence_counts = {}
    per_sequence = {}
    for sequence in sequences:
        # Sequence identities are local to each recording. Never carry a
        # tracker or gallery from one benchmark sequence into another.
        if args.tracker == "objecthunter":
            runner = ObjectHunterRunner(
                embedder=embedder,
                target_class=args.target_class,
                observed_only=args.observed_only,
                single_target=args.single_target,
                embedding_refresh=args.embedding_refresh,
                # This adapter intentionally tracks image-space pixels rather
                # than tabletop metres, so use pixel-scale filter noise/gating.
                tracker_kwargs={
                    "confirm_hits": 1,
                    "new_track_confirm_hits": 3,
                    "dormant_timeout_s": args.dormant_timeout,
                    "single_target": args.single_target,
                    "process_noise": 500.0,
                    "measurement_noise": 16.0,
                    "mahalanobis_gate": 1000.0,
                },
            )
        else:
            runner = BoxMOTRunner(args.tracker)
        local_count = 0
        local_detection_frames = []
        local_tracking_frames = []
        for frame_index, image_path, truth in sequence_frames(sequence):
            if args.max_frames and processed >= args.max_frames:
                break
            frame = read_bgr(image_path)
            timestamp = frame_index / 30.0
            input_detections = oracle_detections(truth, timestamp) if args.oracle else None
            detections = detector.detect(frame, timestamp) if input_detections is None else input_detections
            raw_predictions, track_predictions = runner.update(frame, timestamp, detections)
            detection_frames.append((raw_predictions, visible_truth(truth)))
            tracking_frames.append((track_predictions, truth))
            local_detection_frames.append((raw_predictions, visible_truth(truth)))
            local_tracking_frames.append((track_predictions, truth))
            processed += 1
            local_count += 1
        sequence_counts[sequence.name] = local_count
        per_sequence[sequence.name] = {
            "frames_processed": local_count,
            "visible_detection_metrics": detection_metrics(local_detection_frames, args.iou_threshold),
            "tracking_metrics": tracking_metrics(local_tracking_frames, args.iou_threshold),
        }
        if args.max_frames and processed >= args.max_frames:
            break

    result = {
        "benchmark": "ycbmultitrack_rgb_only",
        "dataset_root": str(root.resolve()),
        "tracker": args.tracker,
        "detector": "oracle_visible_ground_truth" if args.oracle else args.model,
        "appearance_encoder": None if args.no_dino else args.embedder_model,
        "frames_processed": processed,
        "sequences": sequence_counts,
        "matching_iou_threshold": args.iou_threshold,
        "confidence": args.confidence,
        "embedding_refresh": args.embedding_refresh,
        "dino_batch_size": args.dino_batch_size,
        "dino_enabled": bool(embedder is not None),
        "per_sequence": per_sequence,
        "visible_detection_metrics": detection_metrics(detection_frames, args.iou_threshold),
        "tracking_metrics": tracking_metrics(tracking_frames, args.iou_threshold),
        "interpretation": "RGB-only image-space tracking; depth and 6-D pose are withheld. Spatial metrics should be restricted to tabletop intervals.",
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
