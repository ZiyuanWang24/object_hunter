"""Prepare YCBMultiTrack RGB/masks as a YOLO segmentation dataset.

The split is sequence-level so adjacent video frames cannot leak between train
and validation. Images are hard-linked when possible to avoid duplicating the
large downloaded dataset.
"""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

import cv2
import yaml


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}
DEFAULT_VAL = {"YCBMultiTrack-Real/005_tomato_soup_can"}


def sequences_under(root: Path) -> list[tuple[str, Path]]:
    output = []
    for dataset in ("YCBMultiTrack-Real", "YCBMultiTrack-Sim"):
        base = root / dataset
        if not base.exists():
            continue
        candidates = [base] if (base / "rgb").is_dir() else sorted(
            path for path in base.rglob("rgb") if (path.parent / "masks").is_dir()
        )
        for rgb in candidates:
            sequence = rgb if rgb.name != "rgb" else rgb.parent
            relative = f"{dataset}/{sequence.relative_to(base).as_posix()}"
            output.append((relative, sequence))
    return output


def images_in(sequence: Path) -> list[Path]:
    return sorted(
        (p for p in (sequence / "rgb").iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS),
        key=lambda p: int(p.stem) if p.stem.isdigit() else p.stem,
    )


def polygon_lines(mask_path: Path, class_id: int, width: int, height: int) -> list[str]:
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return []
    binary = (mask > 0).astype("uint8")
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    lines = []
    for contour in contours:
        if cv2.contourArea(contour) < 12:
            continue
        epsilon = max(0.5, 0.002 * cv2.arcLength(contour, True))
        contour = cv2.approxPolyDP(contour, epsilon, True).reshape(-1, 2)
        if len(contour) < 3:
            continue
        points = []
        for x, y in contour:
            points.extend((max(0.0, min(1.0, float(x) / width)), max(0.0, min(1.0, float(y) / height))))
        lines.append(" ".join([str(class_id), *(f"{value:.6f}" for value in points)]))
    return lines


def link_or_copy(source: Path, destination: Path) -> None:
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--output", default="outputs/ycb_yolo_dataset")
    parser.add_argument("--frame-stride", type=int, default=5)
    parser.add_argument("--val-sequence", action="append", default=[], help="Dataset/sequence path; repeat for multiple holdouts")
    parser.add_argument("--max-frames-per-sequence", type=int, default=0)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    data_root = Path(args.data_root).resolve()
    output = Path(args.output).resolve()
    if output.exists() and args.force:
        shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=True)
    val_sequences = set(args.val_sequence) or DEFAULT_VAL
    sequences = sequences_under(data_root)
    if not sequences:
        raise FileNotFoundError(f"No YCBMultiTrack sequences found under {data_root}")

    class_names = sorted({path.name for _, sequence in sequences for path in (sequence / "masks").iterdir() if path.is_dir()})
    class_ids = {name: index for index, name in enumerate(class_names)}
    for split in ("train", "val"):
        (output / "images" / split).mkdir(parents=True, exist_ok=True)
        (output / "labels" / split).mkdir(parents=True, exist_ok=True)

    counts = {"train": 0, "val": 0, "skipped": 0}
    sequence_counts = {}
    for relative, sequence in sequences:
        split = "val" if relative in val_sequences else "train"
        frames = images_in(sequence)[::max(1, args.frame_stride)]
        if args.max_frames_per_sequence:
            frames = frames[:args.max_frames_per_sequence]
        object_dirs = sorted(path for path in (sequence / "masks").iterdir() if path.is_dir())
        made = 0
        for image_path in frames:
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image is None:
                counts["skipped"] += 1
                continue
            height, width = image.shape[:2]
            stem = f"{relative.replace('/', '__')}__{image_path.stem}"
            destination_image = output / "images" / split / f"{stem}{image_path.suffix.lower()}"
            destination_label = output / "labels" / split / f"{stem}.txt"
            if not destination_image.exists():
                link_or_copy(image_path, destination_image)
            labels = []
            for object_dir in object_dirs:
                labels.extend(polygon_lines(object_dir / image_path.name, class_ids[object_dir.name], width, height))
            destination_label.write_text("\n".join(labels) + ("\n" if labels else ""), encoding="utf-8")
            made += 1
        counts[split] += made
        sequence_counts[relative] = {"split": split, "frames": made}

    dataset_yaml = {
        "path": str(output),
        "train": "images/train",
        "val": "images/val",
        "names": {index: name for name, index in class_ids.items()},
    }
    (output / "data.yaml").write_text(yaml.safe_dump(dataset_yaml, sort_keys=False), encoding="utf-8")
    print(yaml.safe_dump({"output": str(output), "classes": class_names, "counts": counts, "sequences": sequence_counts}, sort_keys=False))


if __name__ == "__main__":
    main()
