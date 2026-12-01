"""Inference adapters shared by the YCB-V and YCBMultiTrack runners."""

from __future__ import annotations

import cv2
import numpy as np

from .tracker import MultiObjectTracker
from .types import Detection, Lifecycle


class ClassAgnosticDetector:
    """Wrap a detector so unknown YCB instances are tracked as one category."""

    def __init__(self, detector):
        self.detector = detector

    def detect(self, frame, timestamp):
        detections = self.detector.detect(frame, timestamp)
        for detection in detections:
            detection.class_name = "object"
            detection.world_position = None
        return detections


def detection_dict(detection: Detection, *, track_id: str | int | None = None) -> dict:
    value = {
        "bbox": tuple(float(x) for x in detection.bbox),
        "center": tuple(float(x) for x in detection.center),
        "confidence": float(detection.confidence),
        "class_name": detection.class_name,
    }
    if detection.mask is not None:
        value["mask"] = detection.mask
    if track_id is not None:
        value["track_id"] = str(track_id)
    return value


def track_dict(track, *, track_id: str | int | None = None) -> dict:
    """Convert an ObjectHunter record into a predicted image-space box."""
    if track.last_detection is None:
        width = height = 10.0
    else:
        x1, y1, x2, y2 = track.last_detection.bbox
        width, height = max(1.0, x2 - x1), max(1.0, y2 - y1)
    cx, cy = map(float, track.position[:2])
    return {
        "bbox": (cx - width / 2, cy - height / 2, cx + width / 2, cy + height / 2),
        "center": (cx, cy),
        "confidence": float(track.detection_confidence),
        "class_name": "object",
        "track_id": str(track_id if track_id is not None else track.object_id),
        "lifecycle": track.lifecycle.value,
    }


class ObjectHunterRunner:
    def __init__(self, detector=None, embedder=None, tracker_kwargs=None):
        self.detector = detector
        self.embedder = embedder
        self.frame_index = 0
        self.tracker = MultiObjectTracker(**(tracker_kwargs or {}))

    def update(self, frame, timestamp, detections=None):
        if detections is None:
            if self.detector is None:
                detections = []
            else:
                detections = self.detector.detect(frame, timestamp)
        detections = list(detections)
        for detection in detections:
            detection.class_name = "object"
            if detection.world_position is None:
                detection.world_position = detection.center.copy()
        if self.embedder is not None and (
            self.frame_index % 8 == 0 or any(d.embedding is None for d in detections)
        ):
            crops = []
            for detection in detections:
                x1, y1, x2, y2 = map(int, detection.bbox)
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
                crop = frame[y1:y2, x1:x2]
                crops.append(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB) if crop.size else frame[:1, :1])
            for detection, embedding in zip(detections, self.embedder.embed(crops)):
                detection.embedding = embedding
        objects = self.tracker.update(detections, timestamp)
        self.frame_index += 1
        predictions = [
            track_dict(track)
            for track in objects
            if track.lifecycle in (Lifecycle.TENTATIVE, Lifecycle.TRACKED, Lifecycle.OCCLUDED)
        ]
        return [detection_dict(detection) for detection in detections], predictions


class BoxMOTRunner:
    def __init__(self, tracker_name: str):
        try:
            from boxmot import BotSort, ByteTrack
        except ImportError as exc:
            raise RuntimeError(
                "BoxMOT is required for this baseline. Install it with: pip install boxmot"
            ) from exc
        names = {"bytetrack": ByteTrack, "botsort": BotSort}
        if tracker_name not in names:
            raise ValueError(f"Unsupported BoxMOT tracker: {tracker_name}")
        self.tracker = names[tracker_name]()

    def update(self, frame, timestamp, detections=None):
        del timestamp
        detections = detections or []
        rows = np.asarray(
            [(*d.bbox, float(d.confidence), 0) for d in detections], dtype=float
        )
        if not len(rows):
            rows = np.empty((0, 6), dtype=float)
        tracks = self.tracker.update(rows, frame)
        predictions = []
        for row in np.asarray(tracks):
            if len(row) < 5:
                continue
            x1, y1, x2, y2 = map(float, row[:4])
            predictions.append(
                {
                    "bbox": (x1, y1, x2, y2),
                    "center": ((x1 + x2) / 2, (y1 + y2) / 2),
                    "confidence": float(row[5]) if len(row) > 5 else 1.0,
                    "class_name": "object",
                    "track_id": str(int(row[4])),
                }
            )
        return [detection_dict(detection) for detection in detections], predictions


def build_yolo_detector(model: str, device: str, confidence: float):
    from .detector import YOLOSegDetector

    return YOLOSegDetector(
        model_path=model,
        confidence=confidence,
        iou=0.45,
        imgsz=640,
        device=device,
        classes=None,
    )


def build_dino_embedder(model: str, device: str, disabled: bool):
    if disabled:
        return None
    from .embedder import DINOv2Embedder

    return DINOv2Embedder(model, device)


def read_bgr(path):
    frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if frame is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return frame
