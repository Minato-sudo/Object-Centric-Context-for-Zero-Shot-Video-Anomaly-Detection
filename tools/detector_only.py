"""Ablation: how far does the detector alone get, without the LVLM?

Each frame is scored by the highest YOLO confidence of a detection whose class the keyword names
(skateboarding -> skateboard, ...), from the same track cache the tracked context uses. The score is
then evaluated exactly like AnyAnomaly's (Gaussian sigma 15, min-max, micro AUROC over all frames).
Types with no detector class (running, loitering, ...) get no detector score.

Also reports where the tracked context scores fire: the share of frames with a non-zero
position/temporal score that are labelled anomalous, next to the share of anomalous frames overall.

    python -m tools.detector_only shtech results/benchmark_tracked
    python -m tools.detector_only ped2 results/ped2_8bit_tracked
"""
import json
import sys
from pathlib import Path

import h5py
import numpy as np
from scipy.ndimage import gaussian_filter1d
from sklearn import metrics

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core.object_context import class_matches  # noqa: E402

COCO_ANOMALY_CLASSES = ["bicycle", "car", "motorcycle", "skateboard", "truck", "bus"]
SHTECH = "skateboarding running loitering car fighting motorcycle bicycle falling jumping throwing hand_truck".split()
DATA = {
    "shtech": dict(frames=Path.home() / "datasets/shanghai/testing", tracks="shanghai_testing_{}.json",
                   labels=ROOT / "third_party/Paper-AnyAnomaly/ground_truth/c-shtech_labels/shtech_{}_label.h5",
                   types=SHTECH),
    "ped2": dict(frames=Path.home() / "datasets/ped2/testing", tracks="ped2_testing_{}.json",
                 labels=ROOT / "ground_truth_extra/c-ped2_labels/m_ped2_{}_label.h5",
                 types=["bicycle-skateboarding-car"]),
}


def auc(scores, labels, sigma=15):
    s = gaussian_filter1d(scores.astype(float), sigma=sigma)
    s = (s - s.min()) / (s.max() - s.min() + 1e-12)
    fpr, tpr, _ = metrics.roc_curve(labels, s, pos_label=1)
    return metrics.auc(fpr, tpr)


def detector_scores(d, video, n, classes):
    tracks = json.loads((ROOT / "results/tracks" / d["tracks"].format(video)).read_text())
    frames = sorted(p.name for p in (d["frames"] / video).iterdir())[:n]
    return np.array([max([det[2] for det in tracks.get(f, []) if det[1] in classes], default=0.0) for f in frames])


def main(dataset, tracked_dir):
    d = DATA[dataset]
    print(f"{'type':<26}{'detector only':>14}{'pos ctx fires in anomaly':>27}{'temp ctx fires in anomaly':>28}{'anomaly rate':>14}")
    for t in d["types"]:
        keywords = t.split("-")
        classes = {c for c in COCO_ANOMALY_CLASSES if any(class_matches(k, c) for k in keywords)}
        res = json.loads((ROOT / tracked_dir / f"results/{dataset}/{t}/3/qwen_vllm_proposed_{dataset}_{t}_3.json").read_text())
        with h5py.File(str(d["labels"]).format(t), "r") as f:
            gt = [np.array(f[k]) for k in f]
        labels = np.concatenate([g[: len(r["scores"])] for g, r in zip(gt, res)])
        det = auc(np.concatenate([detector_scores(d, r["video"], len(r["scores"]), classes) for r in res]), labels) \
            if classes else None
        share = []
        for key in ("scores_wa", "scores_tc"):
            fires = np.concatenate([np.array(r[key]) for r in res]) > 0
            share.append(f"{labels[fires].mean() * 100:.1f}% of {fires.sum()}" if fires.any() else "never")
        det_s = f"{det * 100:.1f}" if det is not None else "no class"
        print(f"{t:<26}{det_s:>14}{share[0]:>27}{share[1]:>28}{labels.mean() * 100:>13.1f}%")


if __name__ == "__main__":
    main(*sys.argv[1:3])
