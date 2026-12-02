"""Clean apples-to-apples YCBMultiTrack evaluation.

Every configuration reads the same RGB frames, resets the tracker per video,
uses the same score/matching settings, and writes per-sequence plus overall
metrics. DINO crops are batched across consecutive frames before temporal
tracking is updated, preserving frame order while avoiding thousands of tiny
embedding calls.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from objecthunter.benchmark_runtime import ObjectHunterRunner, build_dino_embedder, build_yolo_detector, read_bgr
from objecthunter.benchmarking import detection_metrics, tracking_metrics
from objecthunter.types import Detection

from evaluate_ycbmultitrack import find_sequences, oracle_detections, sequence_frames, visible_truth


def _crop(frame, detection):
    x1, y1, x2, y2 = map(int, detection.bbox)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
    crop = frame[y1:y2, x1:x2]
    return cv2.cvtColor(crop, cv2.COLOR_BGR2RGB) if crop.size else frame[:1, :1]


def evaluate_sequence(sequence, detector, embedder, args):
    runner = ObjectHunterRunner(
        detector=None,
        embedder=None,
        target_class=args.target_class,
        observed_only=False,
        single_target=False,
        embedding_refresh=args.embedding_refresh,
        tracker_kwargs={
            "confirm_hits": 1,
            "new_track_confirm_hits": 3,
            "dormant_timeout_s": args.dormant_timeout,
            "process_noise": 500.0,
            "measurement_noise": 16.0,
            "mahalanobis_gate": 1000.0,
        },
    )
    detection_frames = []
    tracking_frames = []
    batch = []

    def flush():
        if not batch:
            return
        embeddings = []
        counts = []
        if embedder is not None:
            crops = []
            for item in batch:
                counts.append(len(item[3]))
                crops.extend(_crop(item[0], detection) for detection in item[3])
            embeddings = embedder.embed(crops) if crops else []
        offset = 0
        for frame, frame_index, truth, detections in batch:
            count = len(detections)
            frame_embeddings = embeddings[offset : offset + count] if embedder is not None else None
            offset += count
            timestamp = frame_index / 30.0
            raw_predictions, track_predictions = runner.update(
                frame,
                timestamp,
                detections,
                embeddings=frame_embeddings,
            )
            detection_frames.append((raw_predictions, visible_truth(truth)))
            tracking_frames.append((track_predictions, truth))
        batch.clear()

    for frame_index, image_path, truth in sequence_frames(sequence):
        frame = read_bgr(image_path)
        timestamp = frame_index / 30.0
        detections = oracle_detections(truth, timestamp) if args.oracle else detector.detect(frame, timestamp)
        batch.append((frame, frame_index, truth, detections))
        if len(batch) >= args.dino_batch_size:
            flush()
    flush()
    return {
        "frames_processed": len(tracking_frames),
        "visible_detection_metrics": detection_metrics(detection_frames, args.iou_threshold),
        "tracking_metrics": tracking_metrics(tracking_frames, args.iou_threshold),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--model", default="yolo11n-seg.pt")
    parser.add_argument("--embedder-model", default="models/dinov2-small")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--confidence", type=float, default=0.35)
    parser.add_argument("--no-dino", action="store_true")
    parser.add_argument("--oracle", action="store_true")
    parser.add_argument("--target-class")
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    parser.add_argument("--dormant-timeout", type=float, default=1.0)
    parser.add_argument("--embedding-refresh", type=int, default=3)
    parser.add_argument("--dino-batch-size", type=int, default=32)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    root = Path(args.dataset_root)
    sequences = find_sequences(root)
    if not sequences:
        raise FileNotFoundError(f"No YCBMultiTrack sequences found below {root}")
    detector = None if args.oracle else build_yolo_detector(args.model, args.device, args.confidence)
    embedder = None
    if not args.no_dino and not args.oracle:
        embedder = build_dino_embedder(args.embedder_model, args.device, disabled=False)

    per_sequence = {}
    for index, sequence in enumerate(sequences, start=1):
        print(f"[{index}/{len(sequences)}] {sequence.name}", flush=True)
        result = evaluate_sequence(sequence, detector, embedder, args)
        per_sequence[sequence.name] = result
        print(
            f"  frames={result['frames_processed']} "
            f"det_f1={result['visible_detection_metrics']['f1']:.3f} "
            f"idf1={result['tracking_metrics']['idf1']:.3f}",
            flush=True,
        )

    total_frames = sum(item["frames_processed"] for item in per_sequence.values())
    total_gt = sum(item["visible_detection_metrics"]["ground_truth_instances"] for item in per_sequence.values())
    total_pred = sum(item["visible_detection_metrics"]["predicted_instances"] for item in per_sequence.values())
    total_matched = sum(item["visible_detection_metrics"]["matched_instances"] for item in per_sequence.values())
    det_precision = total_matched / total_pred if total_pred else 0.0
    det_recall = total_matched / total_gt if total_gt else 0.0
    det_f1 = 2 * det_precision * det_recall / (det_precision + det_recall) if det_precision + det_recall else 0.0
    total_idtp = sum(item["tracking_metrics"]["idtp"] for item in per_sequence.values())
    total_idfp = sum(item["tracking_metrics"]["idfp"] for item in per_sequence.values())
    total_idfn = sum(item["tracking_metrics"]["idfn"] for item in per_sequence.values())
    idf1 = 2 * total_idtp / (2 * total_idtp + total_idfp + total_idfn) if (2 * total_idtp + total_idfp + total_idfn) else 0.0
    overall = {
        "frames_processed": total_frames,
        "visible_detection_metrics": {
            "ground_truth_instances": total_gt,
            "predicted_instances": total_pred,
            "matched_instances": total_matched,
            "precision": det_precision,
            "recall": det_recall,
            "f1": det_f1,
        },
        "tracking_metrics": {
            "ground_truth_instances": sum(item["tracking_metrics"]["ground_truth_instances"] for item in per_sequence.values()),
            "predicted_instances": sum(item["tracking_metrics"]["predicted_instances"] for item in per_sequence.values()),
            "idtp": total_idtp,
            "idfp": total_idfp,
            "idfn": total_idfn,
            "idf1": idf1,
            "id_switches": sum(item["tracking_metrics"]["id_switches"] for item in per_sequence.values()),
            "recovery_events": sum(item["tracking_metrics"]["recovery_events"] for item in per_sequence.values()),
            "recovery_successes": sum(item["tracking_metrics"]["recovery_successes"] for item in per_sequence.values()),
        },
    }
    events = overall["tracking_metrics"]["recovery_events"]
    successes = overall["tracking_metrics"]["recovery_successes"]
    overall["tracking_metrics"]["recovery_rate"] = successes / events if events else None
    output = {
        "benchmark": "ycbmultitrack_clean_matrix",
        "dataset_root": str(root.resolve()),
        "detector": "oracle_visible_ground_truth" if args.oracle else args.model,
        "appearance_encoder": None if embedder is None else args.embedder_model,
        "confidence": args.confidence,
        "iou_threshold": args.iou_threshold,
        "embedding_refresh": args.embedding_refresh,
        "dino_batch_size": args.dino_batch_size,
        "sequence_count": len(sequences),
        "overall": overall,
        "per_sequence": per_sequence,
    }
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(overall, indent=2))
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
