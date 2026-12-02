"""Record a short annotated real-data replay from the local browser backend."""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np


def post(url: str, payload: dict) -> dict:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.loads(response.read().decode("utf-8"))


def read_mjpeg(url: str, seconds: float):
    with urllib.request.urlopen(url, timeout=30) as response:
        buffer = b""
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            chunk = response.read(8192)
            if not chunk:
                break
            buffer += chunk
            while True:
                start = buffer.find(b"\xff\xd8")
                if start < 0:
                    buffer = buffer[-1:]
                    break
                end = buffer.find(b"\xff\xd9", start + 2)
                if end < 0:
                    buffer = buffer[start:]
                    break
                jpeg = buffer[start : end + 2]
                buffer = buffer[end + 2 :]
                frame = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
                if frame is not None:
                    yield frame


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8765")
    parser.add_argument("--seconds", type=float, default=12.0)
    parser.add_argument("--output", type=Path, default=Path("docs/media/ycb_real_live_replay_demo.mp4"))
    args = parser.parse_args()

    post(
        f"{args.base_url}/api/benchmark/load",
        {
            "dataset": "YCBMultiTrack-Real",
            "sequence": "006_mustard_bottle_010_potted_meat_can_005_tomato_soup_can",
            "tracker": "objecthunter",
            "oracle": False,
        },
    )
    for _ in range(30):
        with urllib.request.urlopen(f"{args.base_url}/api/benchmark/state", timeout=10) as response:
            state = json.loads(response.read().decode("utf-8"))
        if state.get("status", "").startswith("Ready"):
            break
        time.sleep(1)
    post(f"{args.base_url}/api/benchmark/control", {"action": "play"})

    writer = None
    frames = 0
    try:
        for frame in read_mjpeg(f"{args.base_url}/benchmark.mjpg?demo={time.time_ns()}", args.seconds):
            if writer is None:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                height, width = frame.shape[:2]
                writer = cv2.VideoWriter(
                    str(args.output),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    24.0,
                    (width, height),
                )
            writer.write(frame)
            frames += 1
    finally:
        if writer is not None:
            writer.release()
        try:
            post(f"{args.base_url}/api/benchmark/control", {"action": "restart"})
        except Exception:
            pass
    print(f"Recorded {frames} annotated frames to {args.output}")


if __name__ == "__main__":
    main()
