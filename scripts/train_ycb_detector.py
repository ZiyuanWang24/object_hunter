"""Fine-tune a YOLO segmentation detector on the prepared YCB dataset."""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="outputs/ycb_yolo_dataset/data.yaml")
    parser.add_argument("--model", default="yolo11n-seg.pt")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--project", default="outputs/ycb_training")
    parser.add_argument("--name", default="yolo11n_ycb")
    args = parser.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.model)
    results = model.train(
        data=str(Path(args.data).resolve()),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=args.project,
        name=args.name,
        exist_ok=True,
        pretrained=True,
        patience=12,
        cache=False,
        amp=True,
        plots=True,
        close_mosaic=5,
    )
    print(results)
    print(f"best_weights={Path(args.project) / args.name / 'weights' / 'best.pt'}")


if __name__ == "__main__":
    main()
