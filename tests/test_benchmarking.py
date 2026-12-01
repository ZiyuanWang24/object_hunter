import numpy as np

from objecthunter.benchmarking import detection_metrics, mask_iou, tracking_metrics


def box(x, track_id=None):
    value = {"bbox": (x, 0, x + 10, 10), "center": (x + 5, 5), "class_name": "object"}
    if track_id is not None:
        value["track_id"] = track_id
    return value


def test_mask_iou_and_detection_metrics():
    mask = np.zeros((10, 10), dtype=np.uint8)
    mask[2:5, 2:5] = 1
    prediction = box(0)
    truth = box(0)
    prediction["mask"] = mask
    truth["mask"] = mask.copy()
    metrics = detection_metrics([([prediction], [truth])])
    assert metrics["f1"] == 1.0
    assert metrics["mean_mask_iou"] == 1.0
    assert mask_iou(mask, mask) == 1.0


def test_tracking_metrics_counts_recovery_and_id_switch():
    frames = [
        ([box(0, "a")], [{**box(0), "track_id": "obj", "visible": True}]),
        ([], [{"track_id": "obj", "visible": False}]),
        ([box(0, "a")], [{**box(0), "track_id": "obj", "visible": True}]),
    ]
    metrics = tracking_metrics(frames)
    # IDF1 is visible-frame-only; hidden frames are scored by recovery below.
    assert metrics["idf1"] == 1.0
    assert metrics["recovery_events"] == 1
    assert metrics["recovery_successes"] == 1

    switched = [
        ([box(0, "a")], [{**box(0), "track_id": "obj", "visible": True}]),
        ([box(0, "b")], [{**box(0), "track_id": "obj", "visible": True}]),
    ]
    assert tracking_metrics(switched)["id_switches"] == 1
