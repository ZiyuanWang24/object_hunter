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


def track_dict(track, *, track_id: str | int | None = None, timestamp: float | None = None) -> dict:
    """Convert an ObjectHunter record into a predicted image-space box."""
    if track.last_detection is None:
        width = height = 10.0
    else:
        x1, y1, x2, y2 = track.last_detection.bbox
        width, height = max(1.0, x2 - x1), max(1.0, y2 - y1)
    cx, cy = map(float, track.position[:2])
    value = {
        "bbox": (cx - width / 2, cy - height / 2, cx + width / 2, cy + height / 2),
        "center": (cx, cy),
        "confidence": float(track.detection_confidence),
        "class_name": track.class_name,
        "track_id": str(track_id if track_id is not None else track.object_id),
        "lifecycle": track.lifecycle.value,
    }
    if timestamp is not None:
        value["observed"] = track.last_observed_at == timestamp
    return value


class ObjectHunterRunner:
    def __init__(self, detector=None, embedder=None, tracker_kwargs=None, target_class=None, observed_only=False, single_target=False, embedding_refresh=3):
        self.detector = detector
        self.embedder = embedder
        self.target_class = target_class.lower() if target_class else None
        self.observed_only = observed_only
        self.single_target = single_target
        self.embedding_refresh = max(1, int(embedding_refresh))
        self.frame_index = 0
        self.tracker = MultiObjectTracker(**(tracker_kwargs or {}))

    def update(self, frame, timestamp, detections=None, embeddings=None):
        if detections is None:
            if self.detector is None:
                detections = []
            else:
                detections = self.detector.detect(frame, timestamp)
        detections = list(detections)
        if self.target_class:
            detections = [
                detection for detection in detections
                if detection.class_name.lower() == self.target_class
            ]
        if self.single_target and detections:
            detections = [max(detections, key=lambda detection: detection.confidence)]
        for detection in detections:
            # Preserve the detector's semantic class so the identity library
            # can compare only same-class candidates. Oracle detections already
            # use the neutral "object" class.
            if not detection.class_name:
                detection.class_name = "object"
            if detection.world_position is None:
                detection.world_position = detection.center.copy()
        if embeddings is not None:
            for detection, embedding in zip(detections, embeddings):
                detection.embedding = embedding
        elif self.embedder is not None and self.frame_index % self.embedding_refresh == 0:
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
        predictions = []
        for track in objects:
            if track.lifecycle not in (Lifecycle.TENTATIVE, Lifecycle.TRACKED, Lifecycle.OCCLUDED):
                continue
            if self.observed_only and track.last_observed_at != timestamp:
                continue
            predictions.append(track_dict(track, timestamp=timestamp))
        return [detection_dict(detection) for detection in detections], predictions


class BoxMOTRunner:
    def __init__(self, tracker_name: str):
        try:
            from boxmot import BotSort, ByteTrack
            from boxmot.trackers.botsort.config import BotSortConfig
            from boxmot.trackers.bytetrack.config import ByteTrackConfig
        except ImportError as exc:
            raise RuntimeError(
                "BoxMOT is required for this baseline. Install it with: pip install boxmot"
            ) from exc
        names = {"bytetrack": ByteTrack, "botsort": BotSort}
        if tracker_name not in names:
            raise ValueError(f"Unsupported BoxMOT tracker: {tracker_name}")
        if tracker_name == "bytetrack":
            config = ByteTrackConfig(track_thresh=0.10, min_hits=1, max_lost_frames=30)
            self.tracker = ByteTrack(config=config)
        else:
            config = BotSortConfig(
                track_high_thresh=0.10,
                track_low_thresh=0.05,
                new_track_thresh=0.10,
                min_hits=1,
                use_embeddings=False,
                use_cmc=False,
            )
            self.tracker = BotSort(config=config)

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
