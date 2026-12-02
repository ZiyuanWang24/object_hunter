import numpy as np
import threading

from objecthunter.benchmarking import detection_metrics, mask_iou, tracking_metrics
from objecthunter.benchmark_replay import BenchmarkReplay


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


def test_play_restarts_completed_replay(monkeypatch, tmp_path):
    replay = BenchmarkReplay(tmp_path)
    with replay.lock:
        replay.state.update({
            "status": "Replay complete",
            "dataset": "YCBMultiTrack-Real",
            "sequence": "005_tomato_soup_can",
            "tracker": "objecthunter",
            "oracle": False,
        })

    calls = []

    def fake_load(dataset, sequence, tracker, oracle):
        calls.append((dataset, sequence, tracker, oracle))
        replay.play_event = threading.Event()

    monkeypatch.setattr(replay, "load", fake_load)
    replay.control("play")

    assert calls == [("YCBMultiTrack-Real", "005_tomato_soup_can", "objecthunter", False)]
    assert replay.play_event.is_set()
    assert replay.get_state()["playing"] is True


def test_restart_control_resets_replay_without_playing(monkeypatch, tmp_path):
    replay = BenchmarkReplay(tmp_path)
    with replay.lock:
        replay.state.update({
            "status": "Paused",
            "dataset": "YCBMultiTrack-Real",
            "sequence": "005_tomato_soup_can",
            "tracker": "objecthunter",
            "oracle": False,
        })

    calls = []

    def fake_load(dataset, sequence, tracker, oracle):
        calls.append((dataset, sequence, tracker, oracle))
        replay.play_event = threading.Event()

    monkeypatch.setattr(replay, "load", fake_load)
    replay.control("restart")

    assert calls == [("YCBMultiTrack-Real", "005_tomato_soup_can", "objecthunter", False)]
    assert not replay.play_event.is_set()
    assert replay.step_event.is_set()
    assert replay.get_state()["playing"] is False
    assert replay.get_state()["status"] == "Ready — press Play or Step"


def test_reset_keeps_mjpeg_sequence_monotonic(tmp_path):
    replay = BenchmarkReplay(tmp_path)
    replay.frame_sequence = 17
    replay._reset_runtime()

    assert replay.frame_sequence == 17
