"""Collects the 107 ShanghaiTech test videos into the authors' layout.

    python -m tools.prepare_shanghai --out ~/datasets \
        --src ~/datasets/shanghai_raw/SHANGHAI/SHANGHAI_Test/frames \
              ~/datasets/shanghai_raw/SHANGHAI/SHANGHAI_TRAIN/frames

The Kaggle copies (nikanvasei, "ShanghaiTech Campus Dataset" Test-Part and Train-Part)
re-split the dataset: the official test videos keep their names (01_0014, ...) but are
spread over both parts, mixed with renamed training videos (01_001, ...). This picks
the official test videos, the ones named in the authors' C-ShT labels, from whichever
part holds them, checks each frame count against those labels, and moves them to
<out>/shanghai/testing/<name>/ (moved, not copied).
"""
import argparse
import json
import os
import shutil
from pathlib import Path

import h5py

ROOT = Path(__file__).resolve().parents[1]
GT = ROOT / "third_party" / "Paper-AnyAnomaly" / "ground_truth"


def official_names():
    """Official test video names -> frame count (None for the multi-event videos, which have
    no single-type label file)."""
    lengths = {}
    for h5 in (GT / "c-shtech_labels").glob("*.h5"):
        with h5py.File(h5) as f:
            for k in f.keys():
                lengths[k] = len(f[k])
    for names in json.loads((GT / "c-shtech-multiple.json").read_text()).values():
        for n in names:
            lengths.setdefault(n, None)
    return lengths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", nargs="+", required=True, help="frames folders of the Kaggle parts")
    ap.add_argument("--out", required=True, help="data_root; videos go to <out>/shanghai/testing")
    args = ap.parse_args()

    dst_root = Path(os.path.expanduser(args.out)) / "shanghai" / "testing"
    dst_root.mkdir(parents=True, exist_ok=True)
    lengths = official_names()
    srcs = [Path(os.path.expanduser(s)) for s in args.src]

    found, missing, total = {}, [], 0
    for name, n_label in sorted(lengths.items()):
        where = [s / name for s in srcs if (s / name).is_dir()] + [dst_root / name] * (dst_root / name).is_dir()
        if not where:
            missing.append(name)
            continue
        n = len(list(where[0].glob("*.jpg")))
        assert n_label is None or n == n_label, f"{name}: {n} frames, labels have {n_label}"
        found[name] = where[0]
        total += n
    assert not missing, f"{len(missing)} test videos not found: {missing}"

    for name, path in found.items():
        if path != dst_root / name:
            shutil.move(str(path), str(dst_root / name))
    print(f"{len(found)} test videos, {total} frames -> {dst_root}; "
          "frame counts match the labels")


if __name__ == "__main__":
    main()
