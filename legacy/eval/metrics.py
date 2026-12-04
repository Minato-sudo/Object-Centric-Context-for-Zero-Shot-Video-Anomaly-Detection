"""Event recall, false alarms per hour and frame AUROC from per-segment scores.

A clip is {"name", "duration", "seg_seconds", "events": [(start_s, end_s)], "scores": {system: [per-segment]}}.
"""
import numpy as np
from sklearn.metrics import roc_auc_score


def alerts_from_scores(scores, thr, seg_seconds, merge_gap=2.0):
    """Segments at or above thr become intervals; intervals less than merge_gap apart are merged."""
    alerts = []
    for i, s in enumerate(scores):
        if s < thr:
            continue
        start, end = i * seg_seconds, (i + 1) * seg_seconds
        if alerts and start - alerts[-1][1] < merge_gap:
            alerts[-1][1] = end
        else:
            alerts.append([start, end])
    return alerts


def _overlaps(a, b):
    return a[0] < b[1] and b[0] < a[1]


def normal_seconds(duration, events):
    covered = 0.0
    for s, e in sorted(events):
        covered += max(0.0, min(e, duration) - max(s, 0.0))
    return max(duration - covered, 0.0)


def frame_labels_and_scores(clip, system, fps=10):
    """Samples each clip at `fps` so AUROC is not dominated by long clips' native frame rate."""
    n_seg = len(clip["scores"][system])
    t = np.arange(0, n_seg * clip["seg_seconds"], 1 / fps)
    seg = np.minimum((t // clip["seg_seconds"]).astype(int), n_seg - 1)
    scores = np.asarray(clip["scores"][system])[seg]
    labels = np.array([any(s <= x < e for s, e in clip["events"]) for x in t], dtype=int)
    return labels, scores


def evaluate(clips, system, thr):
    caught = n_events = false_alarms = 0
    normal_s = 0.0
    all_labels, all_scores = [], []
    for c in clips:
        alerts = alerts_from_scores(c["scores"][system], thr, c["seg_seconds"])
        n_events += len(c["events"])
        caught += sum(any(_overlaps(a, ev) for a in alerts) for ev in c["events"])
        false_alarms += sum(not any(_overlaps(a, ev) for ev in c["events"]) for a in alerts)
        normal_s += normal_seconds(c["duration"], c["events"])
        lab, sc = frame_labels_and_scores(c, system)
        all_labels.append(lab)
        all_scores.append(sc)
    labels, scores = np.concatenate(all_labels), np.concatenate(all_scores)
    auroc = roc_auc_score(labels, scores) if 0 < labels.sum() < len(labels) else float("nan")
    return {
        "threshold": thr,
        "event_recall": caught / n_events if n_events else float("nan"),
        "events": n_events,
        "false_alarms": false_alarms,
        "normal_hours": normal_s / 3600,
        "false_alarms_per_hour": false_alarms / (normal_s / 3600) if normal_s else float("nan"),
        "frame_auroc": auroc,
    }


def pick_threshold(clips, system, target_recall=0.9):
    """Highest threshold that still reaches target_recall on the given (tuning) clips."""
    candidates = sorted({s for c in clips for s in c["scores"][system]}, reverse=True)
    for thr in candidates:
        if thr <= 0:
            break
        if evaluate(clips, system, thr)["event_recall"] >= target_recall:
            return thr
    # Unreachable recall: fall back to the lowest positive score.
    positives = [t for t in candidates if t > 0]
    return positives[-1] if positives else 1e-9
