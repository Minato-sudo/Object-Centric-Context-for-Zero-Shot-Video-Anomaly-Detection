"""Converts UCSD Ped2 to the authors' layout so their unmodified script can run on it.

    python -m tools.prepare_ped2 --ucsd ~/datasets/ucsd/UCSD_Anomaly_Dataset.v1p2 --out ~/datasets

Writes
  <out>/ped2/testing/Test001/000.jpg ...           frames as JPEG (the authors' loader globs *.jpg)
  ground_truth_extra/c-ped2-multiple.json          {"<keywords>": [all 12 test videos]}
  ground_truth_extra/c-ped2.json                   {"<keyword>": [all 12 test videos]}
  ground_truth_extra/c-ped2_labels/*.h5            official frame-level labels, one key per video

Ped2's official labels mark every anomaly without saying which kind, so it is
scored the standard way: one run whose keyword list covers the anomalies that
occur in Ped2, with each segment taking the max over keywords (the authors'
multiple-keyword mode, the same one they use for C-ShT videos with several events).
"""
import argparse
import glob
import json
import os
import re
from pathlib import Path

import cv2
import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GT_DIR = ROOT / "ground_truth_extra"
KEYWORDS = ["bicycle", "skateboarding", "car"]


def parse_gt(m_file):
    """UCSDped2.m lists `TestVideoFile{end+1}.gt_frame = [61:180];` (1-based, inclusive) per test video."""
    ranges = []
    for line in Path(m_file).read_text().splitlines():
        m = re.search(r"gt_frame\s*=\s*\[(.*?)\]", line)
        if m:
            ranges.append([tuple(int(x) for x in part.split(":")) for part in m.group(1).split(",")])
    return ranges


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ucsd", required=True, help="unpacked UCSD_Anomaly_Dataset.v1p2 folder")
    ap.add_argument("--out", required=True, help="data_root; frames go to <out>/ped2/testing")
    args = ap.parse_args()

    test_dir = Path(os.path.expanduser(args.ucsd)) / "UCSDped2" / "Test"
    videos = sorted(p.name for p in test_dir.iterdir() if re.fullmatch(r"Test\d{3}", p.name))
    gt = parse_gt(test_dir / "UCSDped2.m")
    assert len(videos) == len(gt) == 12, (len(videos), len(gt))

    labels = {}
    for name, ranges in zip(videos, gt):
        tifs = sorted(glob.glob(str(test_dir / name / "*.tif")))
        dst = Path(os.path.expanduser(args.out)) / "ped2" / "testing" / name
        dst.mkdir(parents=True, exist_ok=True)
        for i, t in enumerate(tifs):
            out = dst / f"{i:03d}.jpg"
            if not out.exists():
                cv2.imwrite(str(out), cv2.cvtColor(cv2.imread(t, cv2.IMREAD_GRAYSCALE), cv2.COLOR_GRAY2BGR))
        y = np.zeros(len(tifs), dtype=np.uint8)
        for a, b in ranges:
            y[a - 1:b] = 1
        labels[name] = y
        print(f"{name}: {len(tifs)} frames, {int(y.sum())} anomalous")

    tag = "-".join(KEYWORDS)
    (GT_DIR / "c-ped2_labels").mkdir(parents=True, exist_ok=True)
    (GT_DIR / "c-ped2-multiple.json").write_text(json.dumps({tag: videos}, indent=2))
    (GT_DIR / "c-ped2.json").write_text(json.dumps({k: videos for k in KEYWORDS}, indent=2))
    with h5py.File(GT_DIR / "c-ped2_labels" / f"m_ped2_{tag}_label.h5", "w") as f:
        for name in videos:  # h5py iterates keys sorted, matching the sorted video list
            f.create_dataset(name, data=labels[name])
    total = sum(len(v) for v in labels.values())
    print(f"{len(videos)} videos, {total} frames, {sum(int(v.sum()) for v in labels.values())} anomalous; type '{tag}'")


if __name__ == "__main__":
    main()
