"""Stress-test copies of UCSD Ped2: the same 12 test videos and labels under harder imaging conditions.

    python -m tools.make_stress --data_root ~/datasets

Writes <data_root>/ped2_<condition>/testing/TestNNN/*.jpg and the matching label files in
ground_truth_extra/, so every condition runs exactly like Ped2:
    ./tools/run_ped2.sh ...  with DATASET=ped2_lowlight (see README)

Conditions (deterministic, seed 0):
    lowlight  night-time camera: gamma 2.0 then x0.5 brightness, plus mild sensor noise (sigma 4)
    noise     heavy sensor / compression noise: Gaussian, sigma 25 on 0-255
    lowres    distant or cheap camera: 3x downscale (360x240 -> 120x80), bicubic back to 360x240
"""
import argparse
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
GT = ROOT / "ground_truth_extra"
CONDITIONS = ("lowlight", "noise", "lowres")


def degrade(img, condition, rng):
    x = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    if condition == "lowlight":
        x = 0.5 * x ** 2.0 + rng.normal(0, 4 / 255, x.shape)
    elif condition == "noise":
        x = x + rng.normal(0, 25 / 255, x.shape)
    elif condition == "lowres":
        w, h = img.size
        small = img.convert("RGB").resize((w // 3, h // 3), Image.BICUBIC)
        return small.resize((w, h), Image.BICUBIC)
    return Image.fromarray((np.clip(x, 0, 1) * 255).round().astype(np.uint8))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", default=str(Path.home() / "datasets"))
    p.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=CONDITIONS)
    args = p.parse_args()
    src = Path(args.data_root).expanduser() / "ped2" / "testing"
    for cond in args.conditions:
        rng = np.random.default_rng(0)
        out = Path(args.data_root).expanduser() / f"ped2_{cond}" / "testing"
        n = 0
        for video in sorted(src.iterdir()):
            (out / video.name).mkdir(parents=True, exist_ok=True)
            for f in sorted(video.glob("*.jpg")):
                degrade(Image.open(f), cond, rng).save(out / video.name / f.name, quality=95)
                n += 1
        # labels: identical to Ped2, under the new dataset name
        name = f"ped2_{cond}"
        for suffix in (".json", "-multiple.json"):
            shutil.copy(GT / f"c-ped2{suffix}", GT / f"c-{name}{suffix}")
        (GT / f"c-{name}_labels").mkdir(exist_ok=True)
        for h5 in (GT / "c-ped2_labels").glob("*.h5"):
            shutil.copy(h5, GT / f"c-{name}_labels" / h5.name.replace("m_ped2_", f"m_{name}_"))
        print(f"{name}: {n} frames -> {out}")


if __name__ == "__main__":
    main()
