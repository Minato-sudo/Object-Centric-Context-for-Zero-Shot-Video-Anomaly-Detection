"""AnyAnomaly segment scorer for user-written rules.

Wraps the authors' key frame selection (KFS), position context (WinCLIP
attention), temporal context (grid) and late fusion for one 24-frame segment,
so the gate and the demo can call it segment by segment.
"""
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import clip
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "third_party" / "Paper-AnyAnomaly"))

from functions.attn_func import winclip_attention  # noqa: E402
from functions.grid_func import grid_generation  # noqa: E402
from functions.key_func import KFS  # noqa: E402
from functions.text_func import make_text_embedding  # noqa: E402
from utils import generate_output  # noqa: E402

from core import qwen_hf  # noqa: E402

# Class adaption softmaxes each rule against every class in type_list. With a
# single rule that softmax is constant and the attention map is empty, so the
# rules compete against these scene classes instead.
BACKGROUND_CLASSES = ["an empty scene", "trees and bushes", "a wall", "the ground", "the sky"]


def make_cfg(rules, clip_length=24):
    # Avenue settings from the authors' config.py (240x240 input, 48/80/240 windows, no stride).
    cfg = SimpleNamespace(
        clip_length=clip_length,
        out_prompt="Output",
        type_list=list(rules) + BACKGROUND_CLASSES,
        img_size=(240, 240),
        sml_scale=True, mid_scale=True, lge_scale=True,
        sml_size=(48, 48), mid_size=(80, 80), lge_size=(240, 240),
        sml_size_stride=(48, 48), mid_size_stride=(80, 80), lge_size_stride=(240, 240),
    )
    for s in ("sml", "mid", "lge"):
        k, st = getattr(cfg, f"{s}_size"), getattr(cfg, f"{s}_size_stride")
        setattr(cfg, f"{s}_patch_num", ((240 - k[0]) // st[0] + 1, (240 - k[1]) // st[1] + 1))
    return cfg


class AnyAnomalyScorer:
    def __init__(self, model_path="Qwen/Qwen2.5-VL-3B-Instruct", quant="4bit", weights=(0.6, 0.3, 0.1), clip_length=24):
        self.device = torch.device("cuda")
        self.weights = weights
        self.clip_length = clip_length
        self.clip_model, preprocess = clip.load("ViT-B/32", device=self.device)
        self.kfs = KFS(4, clip_length, self.clip_model, preprocess, self.device)
        self.model, self.processor, self.gen_kwargs = qwen_hf.load_lvlm(model_path, quant=quant)
        self._rules = None

    def _set_rules(self, rules):
        if rules == self._rules:
            return
        self.cfg = make_cfg(rules, self.clip_length)
        # One embedding of all classes (template + class adaption, as in the paper).
        self.text_embedding = make_text_embedding(
            self.clip_model, self.device, type_list=self.cfg.type_list, class_adaption=True, template_adaption=True
        )
        self._rules = list(rules)

    def score_segment(self, frame_paths, rules):
        """Scores one segment against every rule; channel scores are max over rules, then fused.

        Returns a dict with the fused score, the key/pc/tc scores, the winning rule and
        reason, the three images the LVLM saw (for the demo), and the LVLM time.
        """
        self._set_rules(rules)
        t0 = time.perf_counter()
        best = {"key": 0.0, "pc": 0.0, "tc": 0.0}
        top_rule, top_reason, top_fused, images = rules[0], "", -1.0, None
        for k_i, rule in enumerate(rules):
            key_idx = self.kfs.call_function(frame_paths, rule)
            main_key = frame_paths[key_idx[0]]
            key_frames = [frame_paths[i] for i in key_idx[1:]]
            pc_image = winclip_attention(self.cfg, main_key, self.text_embedding.clone(), self.clip_model, self.device, True, k_i)
            tc_image = grid_generation(self.cfg, key_frames, rule, self.clip_model, self.device)

            instruction, instruction_tc = qwen_hf.make_instruction(self.cfg, rule)
            messages = [
                qwen_hf.qwen_make_messages(main_key, instruction),
                qwen_hf.qwen_make_messages(pc_image, instruction),
                qwen_hf.qwen_make_messages(tc_image, instruction_tc),
            ]
            responses = qwen_hf.lvlm_test(self.model, self.processor, self.gen_kwargs, messages)
            s = [min(generate_output(r)["score"], 1.0) for r in responses]
            for name, v in zip(("key", "pc", "tc"), s):
                best[name] = max(best[name], v)

            fused = sum(w * v for w, v in zip(self.weights, s))
            if fused > top_fused:
                top_fused, top_rule = fused, rule
                top_reason = max(zip(s, responses))[1].strip()
                images = {"key": main_key, "pc": pc_image, "tc": tc_image}

        score = sum(w * best[n] for w, n in zip(self.weights, ("key", "pc", "tc")))
        return {
            "score": score, **best,
            "rule": top_rule, "reason": top_reason, "images": images,
            "lvlm_seconds": time.perf_counter() - t0,
        }
