"""Reproduce AnyAnomaly on C-Avenue / C-ShT with the authors' script, unmodified.

Runs third_party/Paper-AnyAnomaly/vad_proposed_Qwen_vllm.py, with its vLLM
backend swapped for core.qwen_hf (4-bit transformers). Every other argument is
passed through to the authors' script.

    python -m core.run_benchmark --data_root ~/datasets --dataset avenue --type bicycle
    # fixed paper weights instead of the authors' default grid search on test labels:
    python -m core.run_benchmark --data_root ~/datasets --dataset avenue --type bicycle \
        --grid_search False --alpha 0.6 --beta 0.3 --gamma 0.1 --sigma 15
    # UCSD Ped2, not in the paper (prepare it first with tools/prepare_ped2.py):
    python -m core.run_benchmark --data_root ~/datasets --dataset ped2 --multiple True \
        --type bicycle-skateboarding-car
"""
import argparse
import hashlib
import json
import os
import sys
import types
from pathlib import Path

# The authors' script saves score plots; never open a GUI backend (headless runs, and Tk breaks with some Pillow builds).
os.environ.setdefault("MPLBACKEND", "Agg")

ROOT = Path(__file__).resolve().parents[1]
AA = ROOT / "third_party" / "Paper-AnyAnomaly"

# UCSD Ped2 uses the ShanghaiTech settings: both are campus walkways filmed from above,
# where objects are small relative to the frame (Avenue's 240px window would cover it all).
EXTRA_DATASETS = {"ped2": {"base": "shtech", "frames": "ped2/testing"}}
# Stress-test copies of Ped2 (tools/make_stress.py): same videos and labels, harder imaging conditions.
for _cond in ("lowlight", "noise", "lowres"):
    EXTRA_DATASETS[f"ped2_{_cond}"] = {"base": "shtech", "frames": f"ped2_{_cond}/testing"}


def checkpointed(lvlm_test, path):
    """lvlm_test that saves every answer as soon as it is generated and replays saved answers.

    The authors' script writes its results only after the last video, so a stopped or crashed run
    used to lose the whole type. Each call scores one segment for one keyword; it is identified by
    the key frame's path and the prompt. Answers are appended and flushed one line at a time, so
    a run killed at any moment resumes from the segment it was on.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                rec = json.loads(line)
                done[rec["k"]] = rec["r"]
            except (json.JSONDecodeError, KeyError):  # a line cut off by a kill
                pass
    if done:
        print(f"checkpoint: {len(done)} segment answers already saved in {path}, reusing them")
    out = path.open("a")

    def test(model, processor, generate_kwargs, message_list):
        content = message_list[0][1]["content"]
        key = hashlib.sha1(json.dumps([str(content[0]["image"]), content[1]["text"]]).encode()).hexdigest()
        if key in done:
            return done[key]
        responses = lvlm_test(model, processor, generate_kwargs, message_list)
        out.write(json.dumps({"k": key, "r": responses}) + "\n")
        out.flush()
        os.fsync(out.fileno())
        done[key] = responses
        return responses

    return test


def main():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--data_root", required=True, help="folder holding avenue/ and/or shanghai/")
    p.add_argument("--out_dir", default=str(ROOT / "results" / "benchmark"))
    p.add_argument("--quant", default="4bit", choices=["4bit", "8bit", "bf16"])
    p.add_argument("--context", default="authors", choices=["authors", "tracked"],
                   help="tracked: object-centric context images from YOLO + ByteTrack (core/object_context.py)")
    ours, rest = p.parse_known_args()
    run = argparse.ArgumentParser(add_help=False)
    run.add_argument("--dataset", default="avenue")
    run.add_argument("--type", default="bicycle")
    run, _ = run.parse_known_args(rest)

    # The authors' code writes to ./results relative to the working directory.
    os.makedirs(ours.out_dir, exist_ok=True)
    checkpoint = Path(ours.out_dir).resolve() / "checkpoints" / f"{run.dataset}_{run.type}.jsonl"
    os.chdir(ours.out_dir)
    sys.path[:0] = [str(AA), str(ROOT)]

    from core import qwen_hf

    shim = types.ModuleType("functions.qwen_vllm_func")
    shim.make_instruction = qwen_hf.make_instruction
    shim.qwen_make_messages = qwen_hf.qwen_make_messages
    shim.lvlm_test = checkpointed(qwen_hf.lvlm_test, checkpoint)
    shim.load_lvlm = lambda model_path: qwen_hf.load_lvlm(model_path, quant=ours.quant)
    sys.modules["functions.qwen_vllm_func"] = shim

    # Upstream bug: vad_proposed_Qwen_vllm.py imports four_generation, which
    # grid_func.py does not define. The script never calls it.
    import functions.grid_func as grid_func

    if not hasattr(grid_func, "four_generation"):
        def four_generation(*_, **__):
            raise NotImplementedError("four_generation is missing upstream")
        grid_func.four_generation = four_generation

    import config

    config.share_config["data_root"] = os.path.expanduser(ours.data_root)
    config.share_config["cdata_root"] = str(AA / "ground_truth")

    # Datasets the paper does not use. Each borrows the window sizes, class list and
    # prompt wording of one of the authors' datasets; labels live in ground_truth_extra.
    base_update = config.update_config

    def update_config(args):
        extra = EXTRA_DATASETS.get(args.dataset)
        if extra is None:
            return base_update(args)
        name, args.dataset = args.dataset, extra["base"]
        config.share_config["cdata_root"] = str(ROOT / "ground_truth_extra")
        cfg = base_update(args)
        args.dataset = cfg.dataset_name = name
        cfg.test_data_path = os.path.join(config.share_config["data_root"], extra["frames"])
        cfg.json_path = f"{cfg.cdata_root}/c-{name}.json"
        cfg.m_json_path = f"{cfg.cdata_root}/c-{name}-multiple.json"
        return cfg

    config.update_config = update_config

    import vad_proposed_Qwen_vllm

    if ours.context == "tracked":
        from core import object_context

        object_context.install(vad_proposed_Qwen_vllm, ROOT / "results" / "tracks")

    sys.argv = [sys.argv[0]] + rest
    vad_proposed_Qwen_vllm.main()


if __name__ == "__main__":
    main()
