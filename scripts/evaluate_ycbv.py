"""Evaluate ObjectHunter's RGB detector on BOP/YCB-Video.

This runner uses the BOP YCB-V layout. It evaluates image-space detection,
visible-mask overlap, and projected 2-D localization. It intentionally does
not claim 6-D pose accuracy because ObjectHunter is an RGB tabletop tracker,
not a pose estimator.

Example:
    python scripts/evaluate_ycbv.py --dataset-root data/ycbv --max-frames 100
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from objecthunter.benchmark_runtime import build_yolo_detector, detection_dict, read_bgr
from objecthunter.benchmarking import detection_metrics, mask_bbox


def _scene_root(dataset_root: Path) -> Path:
    candidate = dataset_root / "test"
    return candidate if candidate.exists() else dataset_root


def _image_path(scene: Path, image_id: int) -> Path:
    for suffix in (".png", ".jpg", ".jpeg"):
        candidate = scene / "rgb" / f"{image_id:06d}{suffix}"
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"No RGB image for {scene.name}/{image_id:06d}")


def _load_mask(path: Path) -> np.ndarray | None:
    if not path.exists():
        return None
    import cv2

    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    return mask > 0 if mask is not None else None


def load_scene(scene: Path, obj_ids: set[int] | None = None):
    gt = json.loads((scene / "scene_gt.json").read_text(encoding="utf-8"))
    info_path = scene / "scene_gt_info.json"
    info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else {}
    frame_ids = sorted(int(key) for key in gt)
    for image_id in frame_ids:
        truth = []
        annotations = gt[str(image_id)]
        infos = info.get(str(image_id), [{} for _ in annotations])
        for annotation_index, (annotation, annotation_info) in enumerate(zip(annotations, infos)):
            obj_id = int(annotation["obj_id"])
            if obj_ids and obj_id not in obj_ids:
                continue
            mask = _load_mask(scene / "mask_visib" / f"{image_id:06d}_{annotation_index:06d}.png")
            bbox = None
            if annotation_info.get("bbox_visib"):
                x, y, width, height = annotation_info["bbox_visib"]
                bbox = (float(x), float(y), float(x + width), float(y + height))
            if bbox is None and mask is not None:
                bbox = mask_bbox(mask)
            if bbox is None:
                continue
            truth.append(
                {
                    "track_id": f"{scene.name}:{annotation_index}:{obj_id}",
                    "obj_id": obj_id,
                    "class_name": "object",
                    "bbox": bbox,
                    "center": ((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2),
                    "mask": mask,
                }
            )
        yield image_id, _image_path(scene, image_id), truth


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", required=True, help="BOP ycbv directory containing test/<scene>")
    parser.add_argument("--model", default="yolo11n-seg.pt")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--confidence", type=float, default=0.35)
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    parser.add_argument("--obj-ids", default=None, help="Optional comma-separated BOP object IDs")
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--oracle", action="store_true", help="Use visible GT masks as an upper-bound detector")
    parser.add_argument("--output", default="outputs/benchmarks/ycbv_metrics.json")
    args = parser.parse_args()

    dataset_root = Path(args.dataset_root)
    scene_dirs = sorted(path for path in _scene_root(dataset_root).iterdir() if (path / "scene_gt.json").exists())
    if not scene_dirs:
        raise FileNotFoundError(f"No BOP scenes found below {dataset_root}")
    obj_ids = {int(value) for value in args.obj_ids.split(",")} if args.obj_ids else None
    detector = None if args.oracle else build_yolo_detector(args.model, args.device, args.confidence)
    frame_results = []
    processed = 0
    for scene in scene_dirs:
        for image_id, image_path, truth in load_scene(scene, obj_ids):
            if args.max_frames and processed >= args.max_frames:
                break
            frame = read_bgr(image_path)
            if args.oracle:
                predictions = [dict(item) for item in truth]
                for item in predictions:
                    item["confidence"] = 1.0
            else:
                detections = detector.detect(frame, float(processed))
                predictions = [detection_dict(detection) for detection in detections]
            frame_results.append((predictions, truth))
            processed += 1
        if args.max_frames and processed >= args.max_frames:
            break

    metrics = detection_metrics(frame_results, args.iou_threshold)
    result = {
        "benchmark": "bop_ycbv_image_space",
        "dataset_root": str(dataset_root.resolve()),
        "frames_processed": processed,
        "detector": "oracle_visible_ground_truth" if args.oracle else args.model,
        "device": args.device,
        "matching_iou_threshold": args.iou_threshold,
        "object_ids": sorted(obj_ids) if obj_ids else "all",
        "metrics": metrics,
        "interpretation": "Image-space detection/segmentation/localization only; no 6-D pose claim.",
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
