"""Live demo: AnyAnomaly baseline vs object-centric context, side by side.

    python -m demo.app                 # http://127.0.0.1:7860, 4-bit model
    python -m demo.app --quant 8bit    # closer to the paper, about 3x slower

Tabs
    Live        run both systems on a curated failure-case clip, or your own video and event text
    Replay      full test videos from the saved benchmark scores (instant, no GPU)
    Results     the baseline-vs-improved table over all standard and failure-case sets
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.ndimage import gaussian_filter1d  # noqa: E402
from sklearn import metrics  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core.video import extract_frames, segments  # noqa: E402
from demo.engine import CACHE, WEIGHTS, ground_truth  # noqa: E402
from demo import ui  # noqa: E402  (theme, stylesheet and landing page)

DATA = Path.home() / "datasets"
BLUE, ORANGE, GRAY = "#4f46e5", "#ea580c", "#dfe5ee"
matplotlib.rcParams.update({
    "font.sans-serif": ["Inter", "DejaVu Sans", "sans-serif"],
    "axes.titlecolor": "#0b1220", "text.color": "#1f2a37",
    "figure.facecolor": "#ffffff", "savefig.facecolor": "#ffffff",
})

# Curated clips: (video folder, first frame, number of frames, keywords). Windows are aligned to the
# 24-frame segments of the benchmark runs, so scores match the saved results.
# These are C-ShT failure cases, where the 4-bit model (the precision of our C-ShT runs) shows the difference
# per clip. Ped2 and the stress tests were run at 8-bit; their effect is shown per video in the Replay tab.
EXAMPLES = {
    "C-ShT 01_0136 · car on the walkway (baseline misses it)": ("shanghai/testing/01_0136", 96, 240, ["car"]),
    "C-ShT 01_0162 · bicycle (small, distant)": ("shanghai/testing/01_0162", 0, 192, ["bicycle"]),
    "C-ShT 10_0042 · motorcycle": ("shanghai/testing/10_0042", 216, 216, ["motorcycle"]),
    "C-ShT 01_0028 · running (motion event)": ("shanghai/testing/01_0028", 168, 216, ["running"]),
    "C-ShT 01_0015 · skateboarding (still fails: honest failure case)": ("shanghai/testing/01_0015", 24, 240, ["skateboarding"]),
}

ENGINE = None


def engine(quant):
    global ENGINE
    if ENGINE is None:
        from demo.engine import Engine
        ENGINE = Engine(quant)
    return ENGINE


def auroc(scores, labels):
    if labels is None or labels.min() == labels.max():
        return None
    return metrics.roc_auc_score(labels, gaussian_filter1d(scores.astype(float), 15)) * 100


def plot(n, base, ours, gt, title, start=0):
    fig, ax = plt.subplots(figsize=(10, 3.3), dpi=120)
    ax.set_facecolor("#ffffff")
    x = start + np.arange(n)
    if gt is not None:
        ax.fill_between(x, 0, 1, where=gt[:n] > 0, color=GRAY, step="mid", label="ground-truth anomaly", linewidth=0)
    if len(base):
        ax.fill_between(x[: len(ours)], 0, ours, color=BLUE, alpha=0.07, linewidth=0)
        ax.plot(x[: len(base)], base, color=ORANGE, lw=2.1, label="baseline (authors' context)",
                solid_capstyle="round")
        ax.plot(x[: len(ours)], ours, color=BLUE, lw=2.6, label="improved (object-centric)",
                solid_capstyle="round")
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlim(start, start + max(n - 1, 1))
    ax.grid(axis="y", color="#eef2f7", lw=1.1)
    ax.set_axisbelow(True)
    ax.tick_params(colors="#8792a6", labelsize=8.5, length=0)
    ax.set_xlabel("frame", fontsize=9, color="#5b6472", labelpad=7)
    ax.set_ylabel("anomaly score (fused 0.6/0.3/0.1)", fontsize=9, color="#5b6472", labelpad=8)
    ax.set_title(title, fontsize=11.5, color="#0b1220", fontweight="bold", loc="left", pad=12)
    if ax.get_legend_handles_labels()[0]:  # no empty legend box on the placeholder plot
        leg = ax.legend(loc="upper left", fontsize=8.5, frameon=True, ncol=3, borderpad=0.5,
                        bbox_to_anchor=(0, 1.0))
        leg.get_frame().set_facecolor("#ffffff")
        leg.get_frame().set_edgecolor("#e6ebf2")
        leg.get_frame().set_linewidth(0.8)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    for s_ in ("left", "bottom"):
        ax.spines[s_].set_color("#e6ebf2")
    fig.tight_layout()
    plt.close(fig)  # gradio keeps the Figure object; closing frees pyplot's registry
    return fig


def gallery(seg):
    if not seg:
        return []
    out = []
    for system in ("baseline", "improved"):
        im = seg[system]["images"]
        s = im["scores"]
        if system == "baseline":
            out.append((im["key"], f"key frame · score {s[0]:.1f}"))
        tag = "authors'" if system == "baseline" else ("ours (fell back to authors')" if seg["improved"].get("fallback") else "ours")
        out.append((im["pos"], f"{tag} position · {s[1]:.1f}"))
        out.append((im["tc"], f"{tag} temporal · {s[2]:.1f}"))
    return out


def run_live(example, video, keywords_text, quant):
    if video:
        frames_dir = CACHE / "uploads" / hashlib.sha1(Path(video).read_bytes()).hexdigest()[:12] / "frames"
        frames, _ = extract_frames(video, str(frames_dir))
        frames = frames[: 24 * 15]   # live runs are capped at 15 segments (~15 s of video)
        video_dir, keywords = str(frames_dir), [k.strip().replace(" ", "_") for k in keywords_text.split(",") if k.strip()]
        start = 0
    else:
        rel, start, n, keywords = EXAMPLES[example]
        video_dir = str(DATA / rel)
        frames = sorted(str(p) for p in Path(video_dir).glob("*.jpg"))[start:start + n]
    if not keywords:
        raise gr.Error("Type at least one event, e.g. bicycle, person falling")
    eng = engine(quant)
    track_s = eng.track(video_dir)
    gt_full = ground_truth(video_dir, keywords, 10 ** 6)
    gt = None if gt_full is None else gt_full[start:start + len(frames)]
    segs = segments(frames)
    n = len(segs) * 24
    base, ours, rows, results = [], [], [], []
    yield plot(n, np.array([]), np.array([]), gt, "tracking...", start), "Tracking objects...", [], [], results, 0
    for i, seg in enumerate(segs):
        r = eng.score_segment(seg, keywords)
        results.append(r)
        base += [r["baseline"]["fused"]] * 24
        ours += [r["improved"]["fused"]] * 24
        g = "" if gt is None else ("anomaly" if gt[i * 24:(i + 1) * 24].mean() >= 0.5 else "normal")
        rows.append([i, f"{start + i * 24}-{start + i * 24 + 23}", g, round(r["baseline"]["fused"], 2),
                     round(r["improved"]["fused"], 2), r["improved"]["reason"][:90]])
        title = f"{', '.join(keywords)} · segment {i + 1}/{len(segs)}"
        yield plot(n, np.array(base), np.array(ours), gt, title, start), f"Scoring segment {i + 1} of {len(segs)}...", rows, gallery(r), results, i
    b, o = np.array(base), np.array(ours)
    ab, ao = auroc(b, gt[:n] if gt is not None else None), auroc(o, gt[:n] if gt is not None else None)
    ctx_b = sum(r["baseline"]["ctx_s"] for r in results) / len(results)
    ctx_o = sum(r["improved"]["ctx_s"] for r in results) / len(results)
    lv = sum(r["improved"]["lvlm_s"] for r in results) / len(results)
    fb = sum(r["improved"]["fallback"] for r in results)
    summary = (f"**{len(segs)} segments ({n} frames), keywords: {', '.join(keywords)}, Qwen2.5-VL-3B {quant}.**\n\n"
               + (f"AUROC on this clip: baseline **{ab:.1f}**, improved **{ao:.1f}**.\n\n" if ab is not None else
                  "No frame labels for this clip and keyword, so no AUROC.\n\n")
               + f"Per segment: context images {ctx_b:.2f} s (authors') vs {ctx_o:.2f} s (ours), model {lv:.1f} s per system. "
               + f"Tracking {'loaded from cache' if track_s < 1 else f'took {track_s:.0f} s'}. "
               + f"Improved system fell back to the authors' images in {fb} of {len(segs)} segments (no detection).")
    best = int(np.argmax([r["improved"]["fused"] - r["baseline"]["fused"] for r in results]))
    yield plot(n, b, o, gt, f"{', '.join(keywords)} · done", start), summary + f"\n\nShowing segment {best}, where the two differ most.", rows, gallery(results[best]), results, best


def show_segment(i, results):
    if not results:
        return [], ""
    i = int(min(max(i, 0), len(results) - 1))
    r = results[i]
    return gallery(r), f"**Baseline:** {r['baseline']['reason']}\n\n**Improved:** {r['improved']['reason']}"


# ---------- Replay: saved full-video scores ----------
SPLITS = json.loads((ROOT / "data/splits.json").read_text())["sets"]


def _load(run, dataset, event):
    f = ROOT / run / f"results/{dataset}/{event}/3/qwen_vllm_proposed_{dataset}_{event}_3.json"
    try:
        return json.loads(f.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def replay_events(set_name):
    s = next(s for s in SPLITS if s["name"] == set_name)
    return gr.update(choices=s["events"], value=s["events"][0])


def replay_videos(set_name, event):
    s = next(s for s in SPLITS if s["name"] == set_name)
    res = _load(s["baseline"], s["dataset"], event) or []
    vids = [r["video"] for r in res]
    return gr.update(choices=vids, value=vids[0] if vids else None)


def replay(set_name, event, video):
    s = next(s for s in SPLITS if s["name"] == set_name)
    b, o = _load(s["baseline"], s["dataset"], event), _load(s["improved"], s["dataset"], event)
    if not b or not o or not video:
        return None, "This set has not been run yet."
    rb = next(r for r in b if r["video"] == video)
    ro = next(r for r in o if r["video"] == video)
    fuse = lambda r: sum(w * np.asarray(r[k], float) for w, k in zip(WEIGHTS, ("scores", "scores_wa", "scores_tc")))
    fb, fo = fuse(rb), fuse(ro)
    data_dir = {"shtech": "shanghai"}.get(s["dataset"], s["dataset"])
    gt = ground_truth(str(DATA / data_dir / "testing" / video), event.split("-"), len(fb))
    ab, ao = auroc(fb, gt), auroc(fo, gt)
    txt = f"{video}, {len(fb)} frames. " + (f"AUROC on this video: baseline **{ab:.1f}**, improved **{ao:.1f}**." if ab is not None
                                            else "This video has only one class of frames, so no per-video AUROC.")
    return plot(len(fb), fb, fo, gt, f"{s['name']} · {event} · {video}"), txt


def build(quant):
    with gr.Blocks(title="AnyAnomaly · object-centric video anomaly detection",
                   theme=ui.THEME, css=ui.CSS, head=ui.HEAD,
                   analytics_enabled=False) as app:
        gr.HTML(ui.NAV, elem_classes="aa-raw")
        with gr.Tabs():
            # ---------------------------------------------------------- landing
            with gr.Tab("Overview"):
                gr.HTML(ui.LANDING, elem_classes="aa-raw")

            # ------------------------------------------------------ live demo
            with gr.Tab("Live analysis"):
                with gr.Column(elem_classes="aa-panel"):
                    gr.HTML(elem_classes="aa-raw", value=ui.panel_head(
                        "play", "Score a clip, both systems at once",
                        "Pick a curated failure case, or upload your own video and name the events you care about.",
                        f"Qwen2.5-VL-3B · {quant}"))
                    with gr.Row(equal_height=True):
                        example = gr.Dropdown(list(EXAMPLES), value=list(EXAMPLES)[0],
                                              label="Failure-case clip", scale=3)
                        video = gr.Video(label="…or upload your own video", scale=2)
                        keywords = gr.Textbox(label="Events (comma separated)",
                                              value="bicycle, car", scale=2,
                                              placeholder="bicycle, car, person falling")
                    go = gr.Button("Run baseline and improved", variant="primary",
                                   elem_id="aa-run", elem_classes="aa-run", size="lg")

                with gr.Column(elem_classes="aa-panel"):
                    gr.HTML(elem_classes="aa-raw", value=ui.panel_head(
                        "chart", "Anomaly score per frame",
                        "Orange is the paper's method, blue is object-centric context, the grey band is the labelled window.",
                        "updates per segment"))
                    fig = gr.Plot(label=None, show_label=False,
                                  value=plot(240, np.array([]), np.array([]), None,
                                             "Waiting for a run — both curves appear here, segment by segment"))
                    summary = gr.Markdown(ui.EMPTY_RUN, elem_classes="aa-summary")

                with gr.Column(elem_classes="aa-panel"):
                    gr.HTML(elem_classes="aa-raw", value=ui.panel_head(
                        "eye", "What the model actually saw",
                        "Key frame, then the position and temporal context images for each system — "
                        "the only thing that differs between the two runs."))
                    with gr.Row():
                        gal = gr.Gallery(label="Key frame · authors' context · ours", columns=5,
                                         height=272, scale=4, object_fit="cover", show_label=False)
                    with gr.Row(equal_height=True):
                        seg_i = gr.Number(label="Inspect segment", value=0, precision=0, scale=1)
                        reasons = gr.Markdown(ui.EMPTY_SEG, elem_classes="aa-summary")

                with gr.Column(elem_classes="aa-panel"):
                    gr.HTML(elem_classes="aa-raw", value=ui.panel_head(
                        "grid", "Per-segment breakdown",
                        "Every 24-frame segment with both fused scores and the sentence the improved system wrote."))
                    table = gr.Dataframe(
                        headers=["segment", "frames", "ground truth", "baseline", "improved",
                                 "model's reason (improved)"],
                        label=None, show_label=False, wrap=True)

                state = gr.State([])
                go.click(lambda e, v, k: (yield from run_live(e, v, k, quant)), [example, video, keywords],
                         [fig, summary, table, gal, state, seg_i])
                seg_i.change(show_segment, [seg_i, state], [gal, reasons])

            # --------------------------------------------------------- replay
            with gr.Tab("Replay"):
                names = [s["name"] for s in SPLITS]
                with gr.Column(elem_classes="aa-panel"):
                    gr.HTML(elem_classes="aa-raw", value=ui.panel_head(
                        "layers", "Replay a full test video",
                        "Scores already saved from the end-to-end benchmark runs — instant, and no GPU needed.",
                        "no GPU required"))
                    with gr.Row(equal_height=True):
                        r_set = gr.Dropdown(names, value=names[0], label="Evaluation set", scale=3)
                        # choices change with the chosen set, so accept values outside the initial list
                        r_event = gr.Dropdown(SPLITS[0]["events"], value=SPLITS[0]["events"][0],
                                              label="Event", allow_custom_value=True, scale=2)
                        r_video = gr.Dropdown([], label="Video", allow_custom_value=True, scale=2)
                    r_go = gr.Button("Show saved scores", variant="primary",
                                     elem_classes="aa-run", size="lg")
                with gr.Column(elem_classes="aa-panel"):
                    gr.HTML(elem_classes="aa-raw", value=ui.panel_head(
                        "chart", "Saved per-frame scores",
                        "The same fusion and smoothing as the reported table, recomputed here from the stored scores."))
                    r_fig = gr.Plot(label=None, show_label=False,
                                    value=plot(240, np.array([]), np.array([]), None,
                                               "Pick a set, an event and a video, then press Show"))
                    r_txt = gr.Markdown(ui.EMPTY_REPLAY, elem_classes="aa-summary")
                r_set.change(replay_events, r_set, r_event)
                r_event.change(replay_videos, [r_set, r_event], r_video)
                app.load(replay_videos, [r_set, r_event], r_video)
                r_go.click(replay, [r_set, r_event, r_video], [r_fig, r_txt])

            # ------------------------------------------------------ benchmarks
            with gr.Tab("Benchmarks"):
                with gr.Column(elem_classes="aa-panel"):
                    gr.HTML(elem_classes="aa-raw", value=ui.panel_head(
                        "target", "Baseline vs improved, every set",
                        "Micro AUROC (%), mean over the events in each set, from the full end-to-end runs.",
                        "results/comparison.md"))
                    cmp = ROOT / "results/comparison.md"
                    gr.Markdown(cmp.read_text() if cmp.exists() else "Run `python -m tools.compare` first.",
                                elem_classes="aa-md-flush")
                with gr.Column(elem_classes="aa-panel"):
                    gr.HTML(elem_classes="aa-raw", value=ui.panel_head(
                        "grid", "C-ShT per event",
                        "Where the gain comes from, event by event, at the paper's fixed fusion weights."))
                    gr.Image(str(ROOT / "report/figures/cshT_types.png"), label=None,
                             show_label=False, height=420, show_download_button=False)
        gr.HTML(ui.FOOTER, elem_classes="aa-raw")
    return app


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--quant", default="4bit", choices=["4bit", "8bit"])
    p.add_argument("--port", type=int, default=7860)
    a = p.parse_args()
    build(a.quant).queue().launch(server_name="127.0.0.1", server_port=a.port,
                                   allowed_paths=[str(DATA), str(CACHE)])  # gallery shows dataset frames
