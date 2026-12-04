# AnyAnomaly with object-centric context: zero-shot video anomaly detection that sees small objects

Computer Vision course project, Fall 2026, group G-22: Muhammad Talha Arshad (i232548), Zain Shahid (i232582), Sanaullah Farooqi (i232594).
Baseline paper: **AnyAnomaly: Zero-Shot Customizable Video Anomaly Detection with LVLM**, Ahn et al., WACV 2026
([arXiv 2503.04504](https://arxiv.org/abs/2503.04504), [authors' code](https://github.com/SkiddieAhn/Paper-AnyAnomaly)).

A user types the event to watch for (“bicycle”, “person falling”), and the system flags the video frames where it
happens, with no training. This repository:

1. **Reproduces the baseline** with Qwen2.5-VL-3B on an 8 GB GPU (C-Avenue, C-ShT), using the authors' code unchanged.
2. **Finds where it fails**: small or distant objects, events defined by motion, a new dataset (UCSD Ped2), low model
   precision, and degraded cameras (low light, noise, low resolution).
3. **Improves it**: the two context images are rebuilt around objects found by YOLO11 + ByteTrack
   (`core/object_context.py`). Nothing is trained.
4. **Validates the improvement** on standard and failure-case sets, with a detector-only ablation, and in a live demo.

Report: `report/report.pdf`. Slides: `report/slides.pptx`. Dataset description: `DATASET.md`.
**Step-by-step commands for every deliverable (setup, runs, evaluation, demo, report, slides, packaging): `RUN_GUIDE.md`.**

## Pipeline

```
video ──> 24-frame segments ──> key frame (CLIP) ─┬─> key frame ─────────────────────────────┐
                                                  ├─> position context ┐                     ├─> Qwen2.5-VL scores 0-1 ─> fuse 0.6/0.3/0.1
                                                  └─> temporal context ┘ (2x2 grid)          ┘   ─> smooth ─> anomaly score per frame
  baseline:  context images from the key frame shrunk to 240x240 (WinCLIP attention, fixed window)
  improved:  context images built around the tracked object (YOLO11 + ByteTrack), full resolution
```

## Code layout: baseline vs improved

| Path | Part | What it is |
|---|---|---|
| `third_party/Paper-AnyAnomaly/` | **baseline** | the authors' code and C-ShT / C-Avenue labels, unmodified (their LICENSE inside) |
| `core/qwen_hf.py` | baseline | Qwen2.5-VL via Hugging Face transformers in 4-bit / 8-bit, replacing the authors' vLLM backend (does not fit 8 GB); same prompts |
| `core/run_benchmark.py` | both | runs the authors' script unchanged; `--context authors` (baseline, default) or `--context tracked` (improved); adds Ped2 and the stress sets; checkpoints every answer |
| `core/object_context.py` | **improved** | object-centric position and temporal context images |
| `demo/` | both | live demo: both systems side by side (`demo/engine.py`, `demo/app.py`) |
| `tools/run_*.sh` | both | full benchmark runs, resumable; `tools/pause.sh` pauses any of them |
| `tools/compare.py` | evaluation | baseline vs improved on every standard and failure-case set (`data/splits.json`) |
| `tools/eval_context.sh` | evaluation | fixed-weight scoring and the hybrid (baseline key frames + improved context) |
| `tools/detector_only.py` | evaluation | ablation: the detector alone, without the language model |
| `tools/prepare_*.py`, `tools/make_stress.py` | data | dataset preparation and the stress-test split |
| `tools/package.sh` | | builds the submission zips |
| `tools/make_figures.py` | report | figures from real pipeline outputs |
| `configs/experiments.yaml` | | every experiment's settings and command |
| `results/` | | saved per-frame scores, logs, answer checkpoints and track caches for every run |
| `tests/` | | unit tests (`python -m pytest tests`) |
| `legacy/` | | code from the first plan, never run for the results; not part of the system |

## Installation (tested: Ubuntu, RTX 5050 8 GB, CUDA 12.8, Python 3.12)

```bash
git clone --recursive https://github.com/Minato-sudo/Object-Centric-Context-for-Zero-Shot-Video-Anomaly-Detection.git
cd Object-Centric-Context-for-Zero-Shot-Video-Anomaly-Detection   # --recursive fetches the authors' code into third_party/
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
uv pip install -r requirements.txt
python -m pytest tests          # 5 fast checks, no GPU
```
Pretrained weights (no training in this project) download on first use: Qwen2.5-VL-3B-Instruct (Hugging Face),
CLIP ViT-B/32, YOLO11m. 8 GB of GPU memory is enough for 4-bit and 8-bit.

## Data

See `DATASET.md` for sources, sizes, preprocessing, the failure-case subsets and ethics. In short:

```bash
# UCSD Ped2 (the new dataset): http://www.svcl.ucsd.edu/projects/anomaly/UCSD_Anomaly_Dataset.tar.gz -> ~/datasets/ucsd
python -m tools.prepare_ped2 --ucsd ~/datasets/ucsd/UCSD_Anomaly_Dataset.v1p2 --out ~/datasets
python -m tools.make_stress                 # Ped2 low light / noise / low resolution (or unzip G22_AnyAnomaly_dataset.zip)
# ShanghaiTech (C-ShT): two Kaggle downloads, then collect the 107 official test videos
kaggle datasets download -d nikanvasei/shanghaitech-campus-dataset-test
kaggle datasets download -d nikanvasei/shanghaitech-campus-dataset
python -m tools.prepare_shanghai --out ~/datasets --src <unzipped>/SHANGHAI/SHANGHAI_Test/frames <unzipped>/SHANGHAI/SHANGHAI_TRAIN/frames
# C-Avenue: avenue.zip from the authors' README -> ~/datasets/avenue/testing/frames/01 ... 21
```

## Running the baseline and the improved system

Inference on a benchmark (one event, one system):

```bash
# baseline (the paper's method)
python -m core.run_benchmark --data_root ~/datasets --dataset shtech --type car --out_dir results/benchmark
# improved (object-centric context)
python -m core.run_benchmark --data_root ~/datasets --dataset shtech --type car --out_dir results/benchmark_tracked --context tracked
# options: --quant 4bit|8bit; --dataset avenue|shtech|ped2|ped2_lowlight|ped2_noise|ped2_lowres (Ped2 sets: --multiple True --type bicycle-skateboarding-car)
```

Full runs (each writes per-frame scores to `<out>/results/...json` and a log with “Final AUC”):

```bash
./tools/run_shanghai.sh 4bit                       # C-ShT baseline, ~9 h
CONTEXT=tracked ./tools/run_shanghai.sh 4bit       # C-ShT improved, ~12 h
./tools/run_ped2.sh 4bit 8bit                      # Ped2 baseline
CONTEXT=tracked ./tools/run_ped2.sh 4bit 8bit      # Ped2 improved
./tools/run_stress.sh                              # Ped2 stress tests, both systems, 8-bit, ~2.5 h
./tools/run_avenue.sh 8bit                         # C-Avenue reproduction
```
The ShanghaiTech and Ped2 frames are public datasets and are not in this repository (see `DATASET.md`); the stress-test split is attached to the [release](https://github.com/Minato-sudo/Object-Centric-Context-for-Zero-Shot-Video-Anomaly-Detection/releases). Full run logs (100-500 MB each) are left out; every number comes from the saved scores in `results/`.
Pause any run with `./tools/pause.sh`; run the same command again to resume from the segment it stopped on.

## Evaluation: baseline vs improved on standard and failure-case sets

Everything below works from the saved scores, without a GPU, in about a minute:

```bash
python -m tools.compare                       # main table -> results/comparison.md
./tools/eval_context.sh shtech results/benchmark results/benchmark_tracked results/shtech_hybrid   # context effect alone
python -m tools.detector_only shtech results/benchmark_tracked   # ablation: detector without the LVLM (needs frames)
python -m tools.make_figures                  # report figures (needs frames and a GPU for CLIP)
```

Expected output of `python -m tools.compare` (micro AUROC %, fixed weights 0.6/0.3/0.1):

| Set | Condition | Events | Baseline key only | Baseline fixed | Improved fixed | Gain |
|---|---|---|---|---|---|---|
| C-ShT (all 11 events) | clean | 11 | 74.8 | 74.2 | **84.6** | +10.4 |
| UCSD Ped2 (new dataset) | clean | 1 | 87.6 | 84.4 | **91.2** | +6.8 |
| C-ShT small objects | small / distant objects | 4 | 67.2 | 70.0 | **85.1** | +15.1 |
| C-ShT motion events | defined over time | 3 | 59.0 | 55.6 | **67.2** | +11.6 |
| C-ShT other events | control group | 4 | 94.2 | 92.4 | **97.2** | +4.9 |
| UCSD Ped2, 4-bit | low model precision | 1 | 67.9 | 82.0 | **83.3** | +1.3 |
| Ped2 low light | gamma 2.0, half brightness, noise 4 | 1 | 70.1 | 82.1 | **86.7** | +4.6 |
| Ped2 noise | Gaussian noise, sigma 25 | 1 | 85.1 | 82.4 | **87.3** | +4.9 |
| Ped2 low resolution | 3x downscaled (120x80) | 1 | 85.8 | 88.2 | **90.9** | +2.6 |

Micro AUROC (%), mean over the events in each set. Baseline = AnyAnomaly with the authors' context images; improved = object-centric context (core/object_context.py), full end-to-end run. Fixed = paper weights 0.6/0.3/0.1, sigma 15. Generated by `python -m tools.compare`.

## Live demo

```bash
python -m demo.app            # open http://127.0.0.1:7860
```
- **Live** (4-bit, the precision of the C-ShT runs): pick a curated failure-case clip or upload your own video and
  type the events. Both systems run on the GPU side by side: score curves against the ground truth, per-segment
  scores, the model's one-sentence reasons, and the exact images each system showed the model. About 5-8 s per
  24-frame segment for both systems together (a 240-frame clip takes about a minute).
- **Replay**: any full test video from the saved benchmark scores, instantly, including the 8-bit Ped2 stress tests.
- **Results**: the comparison table and per-event chart.

Expected output (verified, 4-bit; AUROC on the clip, baseline -> improved):

| Live example | Baseline | Improved |
|---|---|---|
| C-ShT 01_0136, car on the walkway | 50.0 | 91.4 |
| C-ShT 01_0162, distant bicycle | 50.0 | 100.0 |
| C-ShT 10_0042, motorcycle | 77.0 | 100.0 |
| C-ShT 01_0028, running | 50.0 | 99.0 |
| C-ShT 01_0015, skateboarding (remaining failure) | 50.0 | 50.0 |

In Replay, for example: Ped2 low light, Test006: 21.8 -> 87.3; Ped2 noise, Test004: 72.6 -> 100. Some videos get
worse (Ped2 noise Test006 and Test012, clean Ped2 Test004); the report discusses why.

## Reproducibility notes

- Greedy decoding; every model answer is checkpointed (`<out>/checkpoints/*.jsonl`), and a resumed run gives
  identical results. Tracks are cached in `results/tracks/`, so re-runs do not re-detect.
- Two evaluations are reported: **fixed** paper weights (no tuning on test labels; our main number) and the authors'
  **default**, which grid-searches weights and smoothing on the test labels (optimistic, reported for comparison).
- The paper's model runs in 16-bit on 24 GB; ours in 4-bit or 8-bit on 8 GB. This is the main known difference.
