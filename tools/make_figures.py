"""Figures for the report (report/figures/).

    python -m tools.make_figures

1. context.png: the two context images for real C-ShT segments, built by the authors' context_generation and by
   ours (core/object_context.py), one segment where ours helped and one where it did not.
2. cshT_types.png: per-type micro AUROC on C-ShT, authors' context vs ours, fixed weights.
3. stress.png: one Ped2 segment under each stress condition, with the authors' position context and ours.

    python -m tools.make_figures [context|types|stress ...]     (default: all; set CUDA_VISIBLE_DEVICES= for CPU)
"""
import json
import sys
from argparse import Namespace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
AA = ROOT / "third_party" / "Paper-AnyAnomaly"
OUT = ROOT / "report" / "figures"
FRAMES = Path.home() / "datasets"
BLUE, ORANGE, INK, MUTED = "#2a78d6", "#eb6834", "#1b2230", "#6c7586"


def scores(run, t):
    return json.loads((ROOT / run / f"results/shtech/{t}/3/qwen_vllm_proposed_shtech_{t}_3.json").read_text())


def pick_segment(t, want_ours_fires):
    """First anomalous segment where the authors' position score is 0 and ours is (or is not) non-zero."""
    import h5py
    base, ours = scores("results/benchmark", t), scores("results/benchmark_tracked", t)
    with h5py.File(AA / f"ground_truth/c-shtech_labels/shtech_{t}_label.h5", "r") as f:
        gt = [np.array(f[k]) for k in f]
    for b, o, g in zip(base, ours, gt):
        for s in range(len(b["scores"]) // 24):
            i = s * 24
            if g[i:i + 24].mean() < 0.9 or b["scores_wa"][i] > 0:
                continue
            if (o["scores_wa"][i] > 0) == want_ours_fires and (not want_ours_fires or o["scores_tc"][i] > 0):
                return b["video"], s, (b["scores_wa"][i], b["scores_tc"][i]), (o["scores_wa"][i], o["scores_tc"][i])
    raise RuntimeError(f"no segment for {t}")


def context_figure():
    import torch
    import clip
    sys.path[:0] = [str(AA), str(ROOT)]
    import os
    cwd = os.getcwd()
    os.chdir(ROOT / "results" / "benchmark")  # the authors' config makes ./results
    import config
    config.share_config["data_root"] = str(FRAMES)
    config.share_config["cdata_root"] = str(AA / "ground_truth")
    from functions.attn_func import winclip_attention
    from functions.grid_func import grid_generation
    from functions.key_func import KFS
    from functions.text_func import make_text_embedding
    from data_loader import clip_path_loader
    from core.object_context import ObjectContext
    os.chdir(cwd)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    clip_model, preprocess = clip.load("ViT-B/32", device=device)
    ctx = ObjectContext(ROOT / "results" / "tracks", clip_model, preprocess, device)
    cases = [("car", True, "car: ours fires, authors' does not"),
             ("skateboarding", False, "skateboarding: both stay at 0")]
    fig, axes = plt.subplots(len(cases), 5, figsize=(13, 2.9 * len(cases)),
                             gridspec_kw={"width_ratios": [1.78, 1, 1, 1, 1]})
    for row, (t, fires, title) in zip(axes, cases):
        args = Namespace(dataset="shtech", type=t, multiple=False, prompt_type=3, anomaly_detect=True, calc_auc=True,
                         calc_video_auc=False, clip_length=24, template_adaption=True, class_adaption=True, kfs_num=4,
                         lge_scale=True, mid_scale=True, sml_scale=True, stride=False,
                         model_path="Qwen/Qwen2.5-VL-3B-Instruct", grid_search=False, sigma_range="1,30",
                         weight_step=0.1, sigma=15, alpha=0.6, beta=0.3, gamma=0.1)
        cfg = config.update_config(args)
        kfs = KFS(cfg.kfs_num, cfg.clip_length, clip_model, preprocess, device)
        video, seg, sb, so = pick_segment(t, fires)
        images = clip_path_loader(str(FRAMES / "shanghai/testing" / video), 24)[seg]
        emb = make_text_embedding(clip_model, device, text=t, type_list=cfg.type_list,
                                  class_adaption=cfg.class_adaption, template_adaption=cfg.template_adaption)
        idx = kfs.call_function(images, t)
        key, keys = images[idx[0]], [images[i] for i in idx[1:]]
        wa = winclip_attention(cfg, key, emb, clip_model, device, cfg.class_adaption, cfg.type_ids[0])
        grid = grid_generation(cfg, keys, t, clip_model, device)
        ours = ctx.build(key, keys, t)
        panels = [(Image.open(key), f"key frame ({video}, segment {seg})"),
                  (wa, f"authors' position  [{sb[0]:.1f}]"), (grid, f"authors' temporal  [{sb[1]:.1f}]"),
                  (ours[0], f"ours: position  [{so[0]:.1f}]"), (ours[1], f"ours: temporal  [{so[1]:.1f}]")]
        for ax, (im, label) in zip(row, panels):
            ax.imshow(np.asarray(im.convert("RGB") if isinstance(im, Image.Image) else im))
            ax.set_title(label, fontsize=9, color=INK)
            ax.set_xticks([]); ax.set_yticks([])
        row[0].set_ylabel(title, fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(OUT / "context.png", dpi=200)
    print("context.png", [pick_segment(t, f) for t, f, _ in cases])


def types_figure():
    rows = [("hand truck", 99.9, 100.0), ("throwing", 90.7, 99.4), ("falling", 86.9, 97.7), ("jumping", 92.0, 91.9),
            ("motorcycle", 77.1, 94.8), ("bicycle", 80.6, 93.0), ("car", 72.6, 91.0), ("running", 58.0, 69.8),
            ("fighting", 66.5, 67.9), ("loitering", 42.3, 64.1), ("skateboarding", 49.8, 61.7)]
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    y = np.arange(len(rows))[::-1]
    for yi, (name, a, o) in zip(y, rows):
        ax.plot([a, o], [yi, yi], color="#c5cad3", lw=2, zorder=1)
    ax.scatter([r[1] for r in rows], y, s=42, color=ORANGE, label="authors' context", zorder=2, edgecolor="white")
    ax.scatter([r[2] for r in rows], y, s=42, color=BLUE, label="ours (tracked objects)", zorder=3, edgecolor="white")
    ax.set_yticks(y, [r[0] for r in rows], fontsize=9, color=INK)
    ax.axvline(50, color=MUTED, lw=1, ls=":")
    ax.set_xlim(38, 102)
    ax.set_xlabel("micro AUROC (%), fixed weights 0.6/0.3/0.1", fontsize=9, color=INK)
    ax.grid(axis="x", color="#e3e6eb", lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="lower right", fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "cshT_types.png", dpi=200)
    print("cshT_types.png")


def stress_figure(video="Test001", seg=5):
    """Rows: clean, low light, noise, low resolution. Columns: key frame, authors' position context, ours.
    Both systems run live (demo.engine, 8-bit, the benchmark settings); each image is labelled with the score
    the model gave that exact image, for the keyword the system scored highest."""
    sys.path[:0] = [str(ROOT)]
    from demo.engine import Engine
    eng = Engine("8bit")
    kws = ["bicycle", "skateboarding", "car"]
    conds = [("ped2", "clean"), ("ped2_lowlight", "low light"), ("ped2_noise", "noise"), ("ped2_lowres", "low resolution")]
    fig, axes = plt.subplots(len(conds), 3, figsize=(7.2, 2.05 * len(conds)))
    for row, (ds, name) in zip(axes, conds):
        vdir = FRAMES / ds / "testing" / video
        eng.track(str(vdir))
        frames = sorted(str(p) for p in vdir.glob("*.jpg"))[seg * 24:(seg + 1) * 24]
        r = eng.score_segment(frames, kws)
        b, o = r["baseline"]["images"], r["improved"]["images"]
        panels = [(Image.open(o["key"]), f"{name}: key frame"),
                  (b["pos"], f"authors' position: {b['scores'][1]:.1f} ({b['keyword']})"),
                  (o["pos"], f"ours: position: {o['scores'][1]:.1f} ({o['keyword']})")]
        for ax, (im, label) in zip(row, panels):
            ax.imshow(np.asarray(im.convert("RGB") if isinstance(im, Image.Image) else Image.open(im).convert("RGB")))
            ax.set_title(label, fontsize=8, color=INK)
            ax.set_xticks([]); ax.set_yticks([])
        print(name, "baseline", [round(v, 1) for v in b["scores"]], b["keyword"], "| ours", [round(v, 1) for v in o["scores"]], o["keyword"])
    fig.tight_layout()
    fig.savefig(OUT / "stress.png", dpi=200)
    print("stress.png", video, "segment", seg)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    which = sys.argv[1:] or ["types", "context", "stress"]
    if "types" in which:
        types_figure()
    if "context" in which:
        context_figure()
    if "stress" in which:
        stress_figure()
