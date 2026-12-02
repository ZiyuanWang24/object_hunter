"""Evaluate OWLv2 text-conditioned detection on a YCB sequence prefix."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, Owlv2ForObjectDetection

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from objecthunter.association import bbox_iou
from scripts.evaluate_ycbmultitrack import sequence_frames, visible_truth


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sequence", default="data/YCBMultiTrack-Real/005_tomato_soup_can")
    parser.add_argument("--model", default="google/owlv2-base-patch16-ensemble")
    parser.add_argument("--query", default="tomato soup can")
    parser.add_argument("--threshold", type=float, default=0.05)
    parser.add_argument("--max-frames", type=int, default=20)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoProcessor.from_pretrained(args.model)
    model = Owlv2ForObjectDetection.from_pretrained(args.model).to(device).eval()
    target_size = None
    total_gt = total_pred = matched = 0
    ious = []
    elapsed = 0.0
    for frame_index, image_path, truth in sequence_frames(Path(args.sequence)):
        if frame_index >= args.max_frames:
            break
        image = Image.open(image_path).convert("RGB")
        visible = visible_truth(truth)
        inputs = processor(text=[[args.query]], images=image, return_tensors="pt")
        inputs = {key: value.to(device) if hasattr(value, "to") else value for key, value in inputs.items()}
        started = time.perf_counter()
        with torch.inference_mode():
            outputs = model(**inputs)
        elapsed += time.perf_counter() - started
        target_size = torch.tensor([image.size[::-1]], device=device)
        results = processor.post_process_grounded_object_detection(
            outputs=outputs,
            threshold=args.threshold,
            target_sizes=target_size,
            text_labels=[[args.query]],
        )[0]
        predictions = [tuple(float(value) for value in box.tolist()) for box in results["boxes"]]
        total_gt += len(visible)
        total_pred += len(predictions)
        used = set()
        for truth_item in visible:
            candidates = sorted(
                ((bbox_iou(prediction, truth_item["bbox"]), index) for index, prediction in enumerate(predictions) if index not in used),
                reverse=True,
            )
            if candidates and candidates[0][0] >= 0.5:
                score, index = candidates[0]
                used.add(index)
                matched += 1
                ious.append(score)
    precision = matched / total_pred if total_pred else 0.0
    recall = matched / total_gt if total_gt else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    print({
        "model": args.model,
        "query": args.query,
        "device": device,
        "frames": min(args.max_frames, frame_index + 1 if "frame_index" in locals() else 0),
        "ground_truth_instances": total_gt,
        "predicted_instances": total_pred,
        "matched_instances": matched,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mean_box_iou": float(np.mean(ious)) if ious else 0.0,
        "inference_fps": min(args.max_frames, frame_index + 1 if "frame_index" in locals() else 0) / elapsed if elapsed else 0.0,
    })


if __name__ == "__main__":
    main()
