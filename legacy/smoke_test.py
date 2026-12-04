"""Day 1 check: score a few segments of one Avenue test video, report speed and peak VRAM,
and estimate how long the full C-Avenue reproduction will take on this GPU.

    python -m tools.smoke_test --frames ~/datasets/avenue/testing/frames/01 --rule "bicycle" --n 3
"""
import argparse
import glob
import os
import time

import torch

from core.scorer import AnyAnomalyScorer
from core.video import segments

AVENUE_TEST_FRAMES = 15324
AVENUE_TYPES = 5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True)
    ap.add_argument("--rule", default="bicycle")
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--quant", default="4bit")
    args = ap.parse_args()

    frames = sorted(glob.glob(os.path.join(os.path.expanduser(args.frames), "*.jpg")))
    t0 = time.perf_counter()
    scorer = AnyAnomalyScorer(quant=args.quant)
    print(f"models loaded in {time.perf_counter() - t0:.1f}s, VRAM {torch.cuda.memory_allocated() / 1e9:.2f} GB")

    times = []
    for i, seg in enumerate(segments(frames)[: args.n]):
        r = scorer.score_segment(seg, [args.rule])
        times.append(r["lvlm_seconds"])
        print(f"seg {i}: score={r['score']:.2f} key={r['key']} pc={r['pc']} tc={r['tc']} "
              f"{r['lvlm_seconds']:.1f}s | {r['reason']}")

    per_seg = sum(times[1:]) / max(len(times) - 1, 1) if len(times) > 1 else times[0]  # skip warm-up
    full_h = AVENUE_TEST_FRAMES / 24 * per_seg * AVENUE_TYPES / 3600
    print(f"\n{per_seg:.1f}s per segment = {24 / per_seg:.1f} FPS | peak VRAM {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
    print(f"estimated full C-Avenue run (5 types x {AVENUE_TEST_FRAMES} frames): {full_h:.1f} h")


if __name__ == "__main__":
    main()
