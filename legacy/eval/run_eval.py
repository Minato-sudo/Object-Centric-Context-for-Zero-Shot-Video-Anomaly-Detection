"""Runs systems A (MOG2), B (AnyAnomaly alone) and C (gate + AnyAnomaly) on labelled clips.

    python -m eval.run_eval --clips data/clips --labels eval/labels/labels.csv \
        --roi_dir data/roi --tune gate_01,wind_02,dog_01

Inputs:
  data/clips/<name>.mp4         your recordings / UCF-Crime clips
  data/roi/<name>.json          perimeter polygon per clip ({"polygon": [[x, y], ...]}, normalised)
                                (or data/roi/default.json for every clip without its own)
  labels.csv                    clip,start_s,end_s,type   (one row per intrusion event)

Everything slow is cached under results/cache/, so re-running only re-does the metrics.
B scores every segment; C reuses B's score for segments that pass the gate and 0
for the rest, and C's time is tracker time + LVLM time of the passed segments only.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

import torch
import yaml

from baselines.mog2 import mog2_segment_scores
from core.video import extract_frames, segments
from eval.metrics import evaluate, pick_threshold
from gate.roi import ROI

ROOT = Path(__file__).resolve().parents[1]
VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".webm"}


def load_json(path, fn):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    out = fn()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(out, f)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--roi_dir", required=True)
    ap.add_argument("--tune", default="", help="comma-separated clip names used only to pick thresholds")
    ap.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    ap.add_argument("--cache", default=str(ROOT / "results" / "cache"))
    ap.add_argument("--out", default=str(ROOT / "results" / "eval_summary.json"))
    args = ap.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    seg_len = cfg["clip_length"]

    events = {}
    with open(args.labels) as f:
        for row in csv.DictReader(f):
            events.setdefault(row["clip"], []).append((float(row["start_s"]), float(row["end_s"])))

    videos = sorted(p for p in Path(args.clips).iterdir() if p.suffix.lower() in VIDEO_EXT)
    clips, frames, rois = [], {}, {}
    for v in videos:
        fp, fps = extract_frames(str(v), os.path.join(args.cache, "frames", v.stem))
        roi_path = Path(args.roi_dir) / f"{v.stem}.json"
        rois[v.stem] = ROI.load(roi_path if roi_path.exists() else Path(args.roi_dir) / "default.json")
        frames[v.stem] = fp
        clips.append({"name": v.stem, "fps": fps, "n_frames": len(fp), "duration": len(fp) / fps,
                      "seg_seconds": seg_len / fps, "events": events.get(v.stem, []), "scores": {}})
    unknown = set(events) - {c["name"] for c in clips}
    if unknown:
        raise SystemExit(f"labels name clips that are not in {args.clips}: {sorted(unknown)}")

    timing = {s: 0.0 for s in "ABC"}
    peak_gb = {}

    # --- A: MOG2 (CPU) ---
    for c in clips:
        r = load_json(os.path.join(args.cache, "mog2", c["name"] + ".json"),
                      lambda: dict(zip(("scores", "seconds"), mog2_segment_scores(frames[c["name"]], rois[c["name"]], seg_len))))
        c["scores"]["A"] = r["scores"]
        timing["A"] += r["seconds"]

    # --- gate: YOLO + ByteTrack ---
    import cv2
    from gate.tracker_gate import TrackerGate
    gate = TrackerGate(cfg["gate"]["yolo_model"], cfg["gate"]["conf"], cfg["gate"]["k"])
    torch.cuda.reset_peak_memory_stats()
    gated = {}
    for c in clips:
        r = load_json(os.path.join(args.cache, "tracks", c["name"] + ".json"),
                      lambda: dict(zip(("tracks", "seconds"), gate.track(frames[c["name"]]))))
        h, w = cv2.imread(frames[c["name"]][0]).shape[:2]
        segs = segments(r["tracks"], seg_len)
        gated[c["name"]] = [gate.check_segment(s, rois[c["name"]], w, h)[0] for s in segs]
        timing["C"] += r["seconds"]
    peak_gb["gate"] = torch.cuda.max_memory_allocated() / 1e9
    del gate
    torch.cuda.empty_cache()

    # --- B: AnyAnomaly on every segment ---
    scorer = None
    torch.cuda.reset_peak_memory_stats()
    for c in clips:
        def run():
            nonlocal scorer
            if scorer is None:
                from core.scorer import AnyAnomalyScorer
                scorer = AnyAnomalyScorer(cfg["model_path"], cfg["quant"], tuple(cfg["weights"]), seg_len)
            out = []
            for i, seg in enumerate(segments(frames[c["name"]], seg_len)):
                r = scorer.score_segment(seg, cfg["rules"])
                r.pop("images")
                out.append(r)
                print(f'{c["name"]} seg {i}: {r["score"]:.2f} [{r["rule"]}] {r["reason"][:80]}', flush=True)
            return out
        rules_tag = hashlib.sha1("|".join(cfg["rules"]).encode()).hexdigest()[:8]
        segs = load_json(os.path.join(args.cache, f"anyanomaly_{rules_tag}", c["name"] + ".json"), run)
        c["scores"]["B"] = [s["score"] for s in segs]
        c["scores"]["C"] = [s["score"] if g else 0.0 for s, g in zip(segs, gated[c["name"]])]
        c["segments"] = [{k: s[k] for k in ("score", "key", "pc", "tc", "rule", "reason")} for s in segs]
        timing["B"] += sum(s["lvlm_seconds"] for s in segs)
        timing["C"] += sum(s["lvlm_seconds"] for s, g in zip(segs, gated[c["name"]]) if g)
    if scorer is not None:
        peak_gb["lvlm"] = torch.cuda.max_memory_allocated() / 1e9

    # --- metrics: thresholds from tuning clips, results on the rest ---
    tune_names = {n for n in args.tune.split(",") if n}
    tune = [c for c in clips if c["name"] in tune_names]
    test = [c for c in clips if c["name"] not in tune_names]
    if not tune:
        print("WARNING: no --tune clips; thresholds are picked on the test clips themselves (optimistic).")
        tune = test
    n_frames = sum(c["n_frames"] for c in clips)
    summary = {"rules": cfg["rules"], "tune_clips": sorted(tune_names), "test_clips": [c["name"] for c in test],
               "segments_gated_fraction": sum(map(sum, gated.values())) / max(sum(map(len, gated.values())), 1),
               "peak_vram_gb": peak_gb, "systems": {}}
    names = {"A": "Motion baseline (MOG2)", "B": "AnyAnomaly alone", "C": "Gate + AnyAnomaly"}
    for s in "ABC":
        thr = pick_threshold(tune, s, cfg["target_recall"])
        m = evaluate(test, s, thr)
        m["fps"] = n_frames / timing[s] if timing[s] else float("nan")
        summary["systems"][names[s]] = m

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=2)
    with open(args.out.replace(".json", "_segments.json"), "w") as f:
        json.dump([{k: c[k] for k in ("name", "events", "seg_seconds", "scores")} | {"segments": c.get("segments", [])}
                   for c in clips], f)

    print("\n| System | Event recall | False alarms / hour | Frame AUROC | FPS | Threshold |")
    print("|---|---|---|---|---|---|")
    for n, m in summary["systems"].items():
        print(f'| {n} | {m["event_recall"]:.2f} ({m["events"]} events) | {m["false_alarms_per_hour"]:.1f} '
              f'| {m["frame_auroc"]:.3f} | {m["fps"]:.2f} | {m["threshold"]:.3f} |')
    print(f'\nPeak VRAM (GB): {peak_gb}   segments passing the gate: {summary["segments_gated_fraction"]:.1%}')


if __name__ == "__main__":
    main()
