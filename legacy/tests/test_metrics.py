from eval.metrics import alerts_from_scores, evaluate, normal_seconds, pick_threshold
from gate.roi import ROI


def clip(scores, events, seg_seconds=1.0):
    return {"name": "c", "duration": len(scores) * seg_seconds, "seg_seconds": seg_seconds,
            "events": events, "scores": {"X": scores}}


def test_alerts_merge_within_two_seconds():
    assert alerts_from_scores([1, 0, 1, 0, 0, 0, 1], 0.5, 1.0) == [[0, 3], [6, 7]]


def test_recall_and_false_alarms():
    c = clip([0, 1, 0, 0, 0, 0, 0, 0, 1, 0], events=[(1.2, 1.8)])
    m = evaluate([c], "X", 0.5)
    assert m["event_recall"] == 1.0
    assert m["false_alarms"] == 1
    assert abs(m["normal_hours"] - 9.4 / 3600) < 1e-9


def test_normal_seconds_clips_events_to_duration():
    assert normal_seconds(10, [(8, 12)]) == 8


def test_pick_threshold_reaches_recall():
    c = clip([0.2, 0.9, 0.0, 0.4, 0.0], events=[(1, 2), (3, 4)])
    assert pick_threshold([c], "X", 1.0) == 0.4
    assert pick_threshold([c], "X", 0.5) == 0.9


def test_roi_contains():
    roi = ROI([[0.25, 0.25], [0.75, 0.25], [0.75, 0.75], [0.25, 0.75]])
    assert roi.contains(320, 240, 640, 480)
    assert not roi.contains(10, 10, 640, 480)
    assert roi.mask(640, 480)[240, 320] == 255
