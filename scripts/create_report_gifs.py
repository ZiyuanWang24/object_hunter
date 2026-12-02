"""Create compact GIF previews for the GitHub benchmark report.

The GIFs are presentation previews only. Benchmark metrics are computed from
every frame in the reported sequence; these previews uniformly sample frames
to keep the repository media small enough for GitHub.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _font(size: int):
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default()


def _sample_indices(total: int, count: int) -> list[int]:
    if total <= 0:
        return []
    if total <= count:
        return list(range(total))
    return np.linspace(0, total - 1, count).astype(int).tolist()


def _read_rgb(path: Path, width: int, height: int | None = None) -> Image.Image:
    frame = cv2.imread(str(path))
    if frame is None:
        raise RuntimeError(f"Could not read {path}")
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(frame)
    if height is None:
        height = round(image.height * width / image.width)
    return image.resize((width, height), Image.Resampling.LANCZOS)


def _save_gif(frames: list[Image.Image], output: Path, duration_ms: int = 120) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(output, save_all=True, append_images=frames[1:], duration=duration_ms, loop=0, optimize=True)


def make_sequence_overview(data_root: Path, output: Path, sequence_names: list[str], count: int) -> None:
    cell_w, cell_h = 320, 214
    title_h = 34
    sequences = []
    for name in sequence_names:
        rgb_dir = data_root / name / "rgb"
        images = sorted(rgb_dir.glob("*.png"), key=lambda p: int(p.stem) if p.stem.isdigit() else p.stem)
        if not images:
            images = sorted(rgb_dir.glob("*.jpg"), key=lambda p: int(p.stem) if p.stem.isdigit() else p.stem)
        if images:
            sequences.append((name, images))
    if not sequences:
        raise RuntimeError("No sequence frames found")

    frame_count = min(count, max(len(images) for _, images in sequences))
    frames = []
    label_font = _font(17)
    small_font = _font(13)
    for progress in np.linspace(0, 1, frame_count):
        canvas = Image.new("RGB", (cell_w * 2, (cell_h + title_h) * 2), (17, 24, 39))
        draw = ImageDraw.Draw(canvas)
        for slot, (name, images) in enumerate(sequences[:4]):
            index = min(int(round(progress * (len(images) - 1))), len(images) - 1)
            image = _read_rgb(images[index], cell_w, cell_h)
            x = (slot % 2) * cell_w
            y = (slot // 2) * (cell_h + title_h) + title_h
            canvas.paste(image, (x, y))
            short_name = name.replace("_", " ")
            if len(short_name) > 42:
                short_name = short_name[:39] + "..."
            draw.rectangle((x, 0 + (slot // 2) * (cell_h + title_h), x + cell_w, title_h + (slot // 2) * (cell_h + title_h)), fill=(17, 24, 39))
            draw.text((x + 8, 7 + (slot // 2) * (cell_h + title_h)), short_name, fill=(245, 245, 245), font=label_font)
            draw.text((x + cell_w - 130, y + cell_h - 24), f"frame {index + 1}/{len(images)}", fill=(255, 220, 120), font=small_font)
        frames.append(canvas)
    _save_gif(frames, output, 140)


def make_video_preview(source: Path, output: Path, count: int, width: int) -> None:
    capture = cv2.VideoCapture(str(source))
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        raise RuntimeError(f"Could not inspect {source}")
    frames = []
    label_font = _font(18)
    for index in _sample_indices(total, count):
        capture.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = capture.read()
        if not ok:
            continue
        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        height = round(image.height * width / image.width)
        image = image.resize((width, height), Image.Resampling.LANCZOS)
        draw = ImageDraw.Draw(image)
        draw.rectangle((0, 0, width, 30), fill=(17, 24, 39))
        draw.text((8, 7), f"frame {index + 1}/{total}", fill=(245, 245, 245), font=label_font)
        frames.append(image)
    capture.release()
    if frames:
        _save_gif(frames, output, 120)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    root = args.project_root
    media = root / "docs" / "media"
    make_sequence_overview(
        root / "data" / "YCBMultiTrack-Real",
        media / "ycb_real_cases_overview.gif",
        [
            "005_tomato_soup_can",
            "005_tomato_soup_can_008_pudding_box_easy",
            "005_tomato_soup_can_008_pudding_box_hard",
            "006_mustard_bottle_010_potted_meat_can_005_tomato_soup_can",
        ],
        20,
    )
    make_video_preview(root / "outputs" / "mujoco_dashboard.mp4", media / "mujoco_dashboard.gif", 48, 640)
    make_video_preview(root / "outputs" / "neural_simulation_overlay.mp4", media / "neural_simulation_overlay.gif", 48, 640)
    print("Created report GIF previews under docs/media")


if __name__ == "__main__":
    main()
