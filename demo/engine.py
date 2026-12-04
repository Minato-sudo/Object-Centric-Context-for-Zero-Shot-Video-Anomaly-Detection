"""Live baseline-vs-improved scoring of one clip, for the demo.

Both systems share everything except the two context images, exactly as in the benchmark runs:
    baseline  the authors' AnyAnomaly: KFS key frame, WinCLIP position context, grid temporal context
    improved  the same key frame, object-centric context images from core/object_context.py
Each segment is scored by Qwen2.5-VL with the authors' prompts; the three scores are fused 0.6/0.3/0.1.
"""
import os
import sys
import time
from argparse import Namespace
from pathlib import Path

import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
AA = ROOT / "third_party" / "Paper-AnyAnomaly"
CACHE = ROOT / "demo" / "cache"
WEIGHTS = (0.6, 0.3, 0.1)


def _authors_modules():
    """Import the authors' functions; their config.py makes ./results in the working directory."""
    sys.path[:0] = [str(AA), str(ROOT)]
    CACHE.mkdir(parents=True, exist_ok=True)
    cwd = os.getcwd()
    os.chdir(CACHE)
    try:
        import config
        from functions.attn_func import winclip_attention
        from functions.grid_func import grid_generation
        from functions.key_func import KFS
        from functions.text_func import make_text_embedding
        from utils import generate_output
    finally:
        os.chdir(cwd)
    return config, winclip_attention, grid_generation, KFS, make_text_embedding, generate_output


def make_cfg(config, keywords):
    """The authors' ShanghaiTech settings (window sizes, prompt wording) for any list of keywords, as for Ped2."""
    args = Namespace(dataset="shtech", type="-".join(keywords), multiple=True, prompt_type=3, anomaly_detect=True,
                     calc_auc=True, calc_video_auc=False, clip_length=24, template_adaption=True,
                     class_adaption=True, kfs_num=4, lge_scale=True, mid_scale=True, sml_scale=True, stride=False,
                     model_path="Qwen/Qwen2.5-VL-3B-Instruct", grid_search=False, sigma_range="1,30",
                     weight_step=0.1, sigma=15, alpha=0.6, beta=0.3, gamma=0.1)
    return config.update_config(args)


def ground_truth(video_dir, keywords, n):
    """Frame labels (0/1) for a benchmark test video and the benchmark's own keywords, else None."""
    parts = Path(video_dir).parts
    name, dataset = parts[-1], parts[-3]
    if dataset == "shanghai" and len(keywords) == 1:
        f = AA / f"ground_truth/c-shtech_labels/shtech_{keywords[0]}_label.h5"
    elif dataset.startswith("ped2") and sorted(keywords) == ["bicycle", "car", "skateboarding"]:
        f = ROOT / f"ground_truth_extra/c-{dataset}_labels/m_{dataset}_bicycle-skateboarding-car_label.h5"
    else:
        return None
    if not f.exists():
        return None
    with h5py.File(f, "r") as fh:
        return np.array(fh[name])[:n] if name in fh else None


class Engine:
    def __init__(self, quant="4bit"):
        import clip
        from core import qwen_hf
        from core.object_context import ObjectContext

        (self.config, self.winclip_attention, self.grid_generation, KFS,
         self.make_text_embedding, self.generate_output) = _authors_modules()
        self.qwen = qwen_hf
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.clip_model, preprocess = clip.load("ViT-B/32", device=self.device)
        self.kfs = KFS(4, 24, self.clip_model, preprocess, self.device)
        self.ctx = ObjectContext(ROOT / "results" / "tracks", self.clip_model, preprocess, self.device)
        self.model, self.processor, self.gen_kwargs = qwen_hf.load_lvlm("Qwen/Qwen2.5-VL-3B-Instruct", quant=quant)
        self.quant = quant

    def _ask(self, cfg, keyword, key, pos, grid):
        ins, ins_tc = self.qwen.make_instruction(cfg, keyword)
        msgs = [self.qwen.qwen_make_messages(key, ins), self.qwen.qwen_make_messages(pos, ins),
                self.qwen.qwen_make_messages(grid, ins_tc)]
        out = self.qwen.lvlm_test(self.model, self.processor, self.gen_kwargs, msgs)
        return [float(self.generate_output(r)["score"]) for r in out], [r.strip() for r in out]

    def track(self, video_dir):
        """Runs (or loads cached) YOLO11 + ByteTrack for the whole video; returns seconds spent."""
        t0 = time.perf_counter()
        self.ctx.tracks.load_video(video_dir)
        return time.perf_counter() - t0

    def score_segment(self, frames, keywords):
        """Both systems on one 24-frame segment. Channel scores are max over keywords, as in the authors' loop."""
        cfg = make_cfg(self.config, keywords)
        res = {s: {"key": 0.0, "pos": 0.0, "tc": 0.0, "reason": "", "images": None, "ctx_s": 0.0, "lvlm_s": 0.0}
               for s in ("baseline", "improved")}
        res["improved"]["fallback"] = False
        best_fused = {"baseline": -1, "improved": -1}
        for k_i, kw in enumerate(keywords):
            idx = self.kfs.call_function(frames, kw)
            key, keys = frames[idx[0]], [frames[i] for i in idx[1:]]

            t0 = time.perf_counter()
            emb = self.make_text_embedding(self.clip_model, self.device, text=kw, type_list=cfg.type_list,
                                           class_adaption=cfg.class_adaption, template_adaption=cfg.template_adaption)
            b_pos = self.winclip_attention(cfg, key, emb, self.clip_model, self.device, cfg.class_adaption, cfg.type_ids[k_i])
            b_grid = self.grid_generation(cfg, keys, kw, self.clip_model, self.device)
            t1 = time.perf_counter()
            ours = self.ctx.build(key, keys, kw)
            t2 = time.perf_counter()
            fallback = ours is None
            o_pos, o_grid = (b_pos, b_grid) if fallback else ours
            res["baseline"]["ctx_s"] += t1 - t0
            res["improved"]["ctx_s"] += t2 - t1

            for system, pos, grid in (("baseline", b_pos, b_grid), ("improved", o_pos, o_grid)):
                t3 = time.perf_counter()
                scores, reasons = self._ask(cfg, kw, key, pos, grid)
                r = res[system]
                r["lvlm_s"] += time.perf_counter() - t3
                for name, v in zip(("key", "pos", "tc"), scores):
                    r[name] = max(r[name], v)
                fused = sum(w * v for w, v in zip(WEIGHTS, scores))
                if fused > best_fused[system]:
                    best_fused[system] = fused
                    r["reason"] = reasons[int(np.argmax(scores))]
                    r["images"] = {"key": key, "pos": pos, "tc": grid, "keyword": kw, "scores": scores}
                    if system == "improved":
                        r["fallback"] = fallback
        for r in res.values():
            r["fused"] = sum(w * r[n] for w, n in zip(WEIGHTS, ("key", "pos", "tc")))
        return res
