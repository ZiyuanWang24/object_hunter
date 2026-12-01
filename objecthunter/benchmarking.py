"""Small, dependency-light metrics used by the public benchmark runners.

The benchmark adapters deliberately keep scoring separate from inference. Ground
truth is only used after predictions have been produced. This makes it possible
to run the same scoring code for neural, oracle-detection, and third-party
tracker baselines.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable

import numpy as np

from .association import bbox_iou


@dataclass
class FrameMatch:
    prediction_index: int
    ground_truth_index: int
    iou: float


def mask_bbox(mask: np.ndarray) -> tuple[float, float, float, float] | None:
    """Return an xyxy box for a non-empty binary mask."""
    ys, xs = np.where(np.asarray(mask) > 0)
    if len(xs) == 0:
        return None
    return float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)


def mask_iou(a: np.ndarray | None, b: np.ndarray | None) -> float | None:
    if a is None or b is None:
        return None
    aa = np.asarray(a) > 0
    bb = np.asarray(b) > 0
    if aa.shape != bb.shape:
        raise ValueError(f"Mask shapes differ: {aa.shape} vs {bb.shape}")
    union = np.logical_or(aa, bb).sum()
    return float(np.logical_and(aa, bb).sum() / union) if union else 0.0


def greedy_match(
    predictions: list[dict],
    ground_truth: list[dict],
    iou_threshold: float = 0.5,
) -> tuple[list[FrameMatch], set[int], set[int]]:
    """Match boxes by descending IoU, optionally requiring matching classes."""
    candidates: list[tuple[float, int, int]] = []
    for pi, prediction in enumerate(predictions):
        for gi, truth in enumerate(ground_truth):
            pclass = prediction.get("class_name")
            gclass = truth.get("class_name")
            if pclass and gclass and pclass != "object" and gclass != "object" and pclass != gclass:
                continue
            score = bbox_iou(prediction["bbox"], truth["bbox"])
            candidates.append((score, pi, gi))
    candidates.sort(reverse=True)
    used_predictions: set[int] = set()
    used_truth: set[int] = set()
    matches: list[FrameMatch] = []
    for score, pi, gi in candidates:
        if score < iou_threshold or pi in used_predictions or gi in used_truth:
            continue
        used_predictions.add(pi)
        used_truth.add(gi)
        matches.append(FrameMatch(pi, gi, float(score)))
    return matches, used_predictions, used_truth


def detection_metrics(
    frame_results: Iterable[tuple[list[dict], list[dict]]],
    iou_threshold: float = 0.5,
) -> dict[str, float | int | None]:
    """Compute detection and localization metrics over visible objects."""
    gt_count = pred_count = matched_count = 0
    box_iou_sum = center_sq_sum = 0.0
    mask_iou_values: list[float] = []
    for predictions, ground_truth in frame_results:
        matches, _, _ = greedy_match(predictions, ground_truth, iou_threshold)
        gt_count += len(ground_truth)
        pred_count += len(predictions)
        matched_count += len(matches)
        for match in matches:
            prediction = predictions[match.prediction_index]
            truth = ground_truth[match.ground_truth_index]
            box_iou_sum += match.iou
            pcenter = np.asarray(prediction.get("center", _bbox_center(prediction["bbox"])), dtype=float)
            gcenter = np.asarray(truth.get("center", _bbox_center(truth["bbox"])), dtype=float)
            center_sq_sum += float(np.sum((pcenter - gcenter) ** 2))
            value = mask_iou(prediction.get("mask"), truth.get("mask"))
            if value is not None:
                mask_iou_values.append(value)
    precision = matched_count / pred_count if pred_count else 0.0
    recall = matched_count / gt_count if gt_count else 0.0
    return {
        "ground_truth_instances": gt_count,
        "predicted_instances": pred_count,
        "matched_instances": matched_count,
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "mean_box_iou": box_iou_sum / matched_count if matched_count else 0.0,
        "mean_mask_iou": float(np.mean(mask_iou_values)) if mask_iou_values else None,
        "center_rmse_px": float(np.sqrt(center_sq_sum / matched_count)) if matched_count else None,
    }


def tracking_metrics(
    frame_results: Iterable[tuple[list[dict], list[dict]]],
    iou_threshold: float = 0.5,
) -> dict[str, float | int | None]:
    """Compute IDF1, ID switches, and visible center error.

    This is global IDF1 over frame-level IoU matches on visible-object frames.
    Fully hidden frames are scored with the separate recovery metrics.
    """
    gt_total = pred_total = 0
    id_switches = 0
    center_sq_sum = 0.0
    co_occurrences: dict[tuple[str, str], int] = defaultdict(int)
    previous: dict[str, str] = {}
    recovery_events = 0
    recovery_successes = 0
    recovery_delays: list[int] = []
    last_visible_frame: dict[str, int] = {}
    last_track_id: dict[str, str] = {}
    hidden_since: dict[str, int] = {}

    for frame_index, (predictions, ground_truth) in enumerate(frame_results):
        visible_truth = [
            item for item in ground_truth
            if item.get("visible", True) and item.get("bbox") is not None
        ]
        matches, _, _ = greedy_match(predictions, visible_truth, iou_threshold)
        # IDF1 is reported on visible-object frames. Fully hidden frames are
        # evaluated separately through reappearance recovery, so a tracker is
        # not penalized merely for predicting a box while no visible mask exists.
        gt_total += len(visible_truth)
        if visible_truth:
            pred_total += len(predictions)
        matched_truth_ids: set[str] = set()
        for match in matches:
            prediction = predictions[match.prediction_index]
            truth = visible_truth[match.ground_truth_index]
            gt_id = str(truth["track_id"])
            track_id = str(prediction["track_id"])
            matched_truth_ids.add(gt_id)
            co_occurrences[(gt_id, track_id)] += 1
            pcenter = np.asarray(prediction.get("center", _bbox_center(prediction["bbox"])), dtype=float)
            gcenter = np.asarray(truth.get("center", _bbox_center(truth["bbox"])), dtype=float)
            center_sq_sum += float(np.sum((pcenter - gcenter) ** 2))
            if gt_id in previous and previous[gt_id] != track_id:
                id_switches += 1
            previous[gt_id] = track_id
            if gt_id in hidden_since:
                recovery_events += 1
                if gt_id in last_track_id and last_track_id[gt_id] == track_id:
                    recovery_successes += 1
                recovery_delays.append(frame_index - hidden_since.pop(gt_id))
            last_visible_frame[gt_id] = frame_index
            last_track_id[gt_id] = track_id

        # The ground-truth adapters mark invisible objects explicitly. Keep a
        # pending occlusion event until the first visible match after the gap.
        for truth in ground_truth:
            gt_id = str(truth["track_id"])
            if not truth.get("visible", True):
                hidden_since.setdefault(gt_id, frame_index)

    # Maximum-weight one-to-one assignment between GT identities and tracker IDs.
    gt_ids = sorted({key[0] for key in co_occurrences})
    track_ids = sorted({key[1] for key in co_occurrences})
    idtp = 0
    if gt_ids and track_ids:
        from scipy.optimize import linear_sum_assignment

        matrix = np.zeros((len(gt_ids), len(track_ids)), dtype=int)
        for (gt_id, track_id), count in co_occurrences.items():
            matrix[gt_ids.index(gt_id), track_ids.index(track_id)] = count
        rows, cols = linear_sum_assignment(-matrix)
        idtp = int(matrix[rows, cols].sum())
    idfp = pred_total - idtp
    idfn = gt_total - idtp
    idf1 = 2 * idtp / (2 * idtp + idfp + idfn) if (2 * idtp + idfp + idfn) else 0.0
    return {
        "ground_truth_instances": gt_total,
        "predicted_instances": pred_total,
        "idtp": idtp,
        "idfp": idfp,
        "idfn": idfn,
        "idf1": idf1,
        "id_switches": id_switches,
        "matched_center_rmse_px": float(np.sqrt(center_sq_sum / idtp)) if idtp else None,
        "recovery_events": recovery_events,
        "recovery_successes": recovery_successes,
        "recovery_rate": recovery_successes / recovery_events if recovery_events else None,
        "mean_recovery_delay_frames": float(np.mean(recovery_delays)) if recovery_delays else None,
    }


def _bbox_center(bbox: tuple[float, float, float, float] | list[float]) -> tuple[float, float]:
    x1, y1, x2, y2 = bbox
    return (0.5 * (x1 + x2), 0.5 * (y1 + y2))
