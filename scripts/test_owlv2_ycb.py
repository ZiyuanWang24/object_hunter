"""Try OWLv2 zero-shot detection on one YCBMultiTrack RGB frame."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import torch
from PIL import Image
from transformers import AutoProcessor, Owlv2ForObjectDetection

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.evaluate_ycbmultitrack import sequence_frames, visible_truth
from objecthunter.association import bbox_iou


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sequence", default="data/YCBMultiTrack-Real/005_tomato_soup_can")
    parser.add_argument("--model", default="google/owlv2-base-patch16-ensemble")
    parser.add_argument("--threshold", type=float, default=0.05)
    parser.add_argument("--query", default="tomato soup can")
    args = parser.parse_args()

    sequence = Path(args.sequence)
    _, image_path, truth = next(sequence_frames(sequence))
    image = Image.open(image_path).convert("RGB")
    gt = visible_truth(truth)
    queries = [[args.query]]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoProcessor.from_pretrained(args.model)
    model = Owlv2ForObjectDetection.from_pretrained(args.model).to(device).eval()
    inputs = processor(text=queries, images=image, return_tensors="pt")
    inputs = {key: value.to(device) if hasattr(value, "to") else value for key, value in inputs.items()}
    with torch.inference_mode():
        outputs = model(**inputs)
    target_sizes = torch.tensor([image.size[::-1]], device=device)
    results = processor.post_process_grounded_object_detection(
        outputs=outputs,
        threshold=args.threshold,
        target_sizes=target_sizes,
        text_labels=queries,
    )[0]
    print(f"model={args.model} device={device} image={image_path}")
    print(f"ground_truth={gt[0]['bbox'] if gt else None}")
    for score, label, box in zip(results["scores"], results["text_labels"], results["boxes"]):
        bbox = tuple(float(value) for value in box.tolist())
        iou = bbox_iou(bbox, gt[0]["bbox"]) if gt else 0.0
        print(f"score={float(score):.4f} label={label!r} bbox={tuple(round(value, 1) for value in bbox)} iou={iou:.3f}")


if __name__ == "__main__":
    main()
