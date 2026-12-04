# Run guide: everything needed for the deliverables

Group G-22: Muhammad Talha Arshad (i232548), Zain Shahid (i232582), Sanaullah Farooqi (i232594).
Project: AnyAnomaly (WACV 2026) as the baseline, improved with object-centric context images.

This guide lists every command needed to set up, reproduce, evaluate, demo, rebuild and submit the project, in the
order you would use them. `README.md` describes the code; `DATASET.md` describes the data.

All commands run from the project folder (`intrusion-anyanomaly/`) unless stated otherwise.

---

## 0. What is submitted, and when

| Deadline | Deliverable | Format | File | How to (re)build |
|---|---|---|---|---|
| 2 Dec | Implementation, models | .zip | `../G22_AnyAnomaly_code.zip` | section 8 |
| 2 Dec | Dataset incl. stress-test split | .zip | `../G22_AnyAnomaly_dataset.zip` | section 8 |
| 3 Dec | Report and documentation | .pdf | `report/report.pdf` | section 6 |
| 4 Dec | Presentation | .pptx | `report/slides.pptx` | section 7 |
| 4 Dec | Live demonstration | app | `python -m demo.app` | section 5 |

Nothing is trained (the method is zero-shot); the "models" are public pretrained weights that download
automatically (Qwen2.5-VL-3B-Instruct, CLIP ViT-B/32, YOLO11m).

---

## 1. One-time setup

Tested on Ubuntu with an RTX 5050 Laptop GPU (8 GB), CUDA 12.8, Python 3.12, Node 20.

```bash
# Python environment (code, evaluation, demo)
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
uv pip install -r requirements.txt
```

```bash
# Only needed to rebuild the slides (section 7)
cd report/slides_src && npm install && cd ../..
```

```bash
# Only needed to rebuild the report PDF (section 6): Tectonic, a self-contained LaTeX engine
curl --proto '=https' --tlsv1.2 -fsSL https://drop-sh.fullyjustified.net | sh   # then move ./tectonic into ~/.local/bin
```

Every later command assumes the environment is active: `source .venv/bin/activate`.

### Quick check (2 minutes, no GPU, no video frames)

Do this first on any machine. It proves the code and the saved results are intact.

```bash
python -m pytest tests          # expected: 5 passed
python -m tools.compare         # expected: the results table below; writes results/comparison.md and .json
```

Expected output of `python -m tools.compare` (micro AUROC %, fixed weights 0.6/0.3/0.1):

| Set | Baseline fixed | Improved fixed | Gain |
|---|---|---|---|
| C-ShT (all 11 events) | 74.2 | 84.6 | +10.4 |
| UCSD Ped2 (new dataset) | 84.4 | 91.2 | +6.8 |
| C-ShT small objects | 70.0 | 85.1 | +15.1 |
| C-ShT motion events | 55.6 | 67.2 | +11.6 |
| C-ShT other events (control) | 92.4 | 97.2 | +4.9 |
| UCSD Ped2, 4-bit | 82.0 | 83.3 | +1.3 |
| Ped2 low light | 82.1 | 86.7 | +4.6 |
| Ped2 noise | 82.4 | 87.3 | +4.9 |
| Ped2 low resolution | 88.2 | 90.9 | +2.6 |

---

## 2. Data

Frames live in `~/datasets/` (another folder works with `--data_root`). Details: `DATASET.md`.

```bash
# UCSD Ped2 (the new dataset), 707 MB
wget http://www.svcl.ucsd.edu/projects/anomaly/UCSD_Anomaly_Dataset.tar.gz -P ~/datasets/ucsd
tar -xzf ~/datasets/ucsd/UCSD_Anomaly_Dataset.tar.gz -C ~/datasets/ucsd
python -m tools.prepare_ped2 --ucsd ~/datasets/ucsd/UCSD_Anomaly_Dataset.v1p2 --out ~/datasets
```

```bash
# Stress-test split (low light, noise, low resolution), deterministic
python -m tools.make_stress
# or unzip G22_AnyAnomaly_dataset.zip and copy frames/ped2_* into ~/datasets/
```

```bash
# ShanghaiTech (C-ShT), needs a Kaggle account and ~/.kaggle/kaggle.json; 21 GB download
kaggle datasets download -d nikanvasei/shanghaitech-campus-dataset-test
kaggle datasets download -d nikanvasei/shanghaitech-campus-dataset
# unzip both, then collect the 107 official test videos (checks every frame count against the labels):
python -m tools.prepare_shanghai --out ~/datasets \
    --src <unzipped>/SHANGHAI/SHANGHAI_Test/frames <unzipped>/SHANGHAI/SHANGHAI_TRAIN/frames
```

C-Avenue (reproduction only): download `avenue.zip` from the authors' README
(https://github.com/SkiddieAhn/Paper-AnyAnomaly) and unpack to `~/datasets/avenue/testing/frames/01 … 21`.

Expected layout:
```
~/datasets/ped2/testing/Test001/000.jpg …          12 videos, 2,010 frames
~/datasets/ped2_{lowlight,noise,lowres}/testing/…   same videos, degraded
~/datasets/shanghai/testing/01_0014/000.jpg …       107 videos, 40,791 frames
```

---

## 3. Running the baseline and the improved system

The two systems differ in one flag: `--context authors` (baseline, the paper's method, default) or
`--context tracked` (improved). Each run saves per-frame scores and prints "Final AUC" in its log.

### One event, by hand

```bash
# baseline
python -m core.run_benchmark --data_root ~/datasets --dataset shtech --type car --out_dir results/benchmark
# improved
python -m core.run_benchmark --data_root ~/datasets --dataset shtech --type car --out_dir results/benchmark_tracked --context tracked
```
Options: `--quant 4bit|8bit` (default 4bit); `--dataset avenue|shtech|ped2|ped2_lowlight|ped2_noise|ped2_lowres`.
For the Ped2 sets add `--multiple True --type bicycle-skateboarding-car`.

### Full experiments (GPU; times measured on the RTX 5050)

| Experiment | Command | Time |
|---|---|---|
| C-ShT baseline, 4-bit | `./tools/run_shanghai.sh 4bit` | ~9-11 h |
| C-ShT improved, 4-bit | `CONTEXT=tracked ./tools/run_shanghai.sh 4bit` | ~12 h |
| Ped2 baseline | `./tools/run_ped2.sh 4bit 8bit` | ~20-25 min per precision at 8-bit, less at 4-bit |
| Ped2 improved | `CONTEXT=tracked ./tools/run_ped2.sh 4bit 8bit` | same, plus tracking |
| Ped2 stress tests, both systems, 8-bit | `./tools/run_stress.sh` | ~2.5 h |
| C-Avenue reproduction | `./tools/run_avenue.sh 4bit` and `./tools/run_avenue.sh 8bit` | a few hours |

Pause and resume:
```bash
./tools/pause.sh          # stops any running benchmark; every model answer is already saved
```
Run the same command again to resume: it continues from the segment it stopped on, with identical results.
`run_shanghai.sh` also retries a crashed event up to 3 times.

Run long jobs detached so closing the terminal does not stop them, for example:
```bash
setsid nohup ./tools/run_stress.sh > results/stress_all.log 2>&1 < /dev/null &
```

Do not run a benchmark and the demo at the same time: both need the 8 GB GPU.

---

## 4. Evaluation: baseline vs improved on standard and failure-case sets

All of these read the saved scores; only the last two need the video frames.

```bash
python -m tools.compare                       # main table, every standard / failure-case / stress set (data/splits.json)
./tools/eval_context.sh shtech results/benchmark results/benchmark_tracked results/shtech_hybrid   # context effect alone
./tools/eval_context.sh ped2 results/ped2_8bit results/ped2_8bit_tracked results/ped2_8bit_hybrid
python -m tools.detector_only shtech results/benchmark_tracked   # ablation: detector without the LVLM (needs frames)
python -m tools.detector_only ped2 results/ped2_8bit_tracked
```
Expected: the hybrid Ped2 line ends `fixed Final AUC: 0.9145`; detector-only on Ped2 prints `88.3`.

Fixed-weight score of any single saved run (no model is loaded):
```bash
python -m core.run_benchmark --data_root ~/datasets --dataset ped2_noise --type bicycle-skateboarding-car --multiple True \
    --out_dir results/ped2_noise_8bit_tracked --anomaly_detect False --grid_search False --alpha 0.6 --beta 0.3 --gamma 0.1 --sigma 15
# expected: Final AUC: 0.8725
```

Report figures (GPU, frames needed):
```bash
python -m tools.make_figures            # all three: context.png, cshT_types.png, stress.png -> report/figures/
python -m tools.make_figures stress     # just one
```

---

## 5. Live demo (presentation on 4 Dec)

### Start

```bash
source .venv/bin/activate
python -m demo.app                # open http://127.0.0.1:7860 in a browser
```
`--quant 8bit` is closer to the paper but about 3x slower; 4-bit is the setting the live examples were checked with.
The first start after a reboot takes about a minute (model loading). Stop the demo with Ctrl+C in its terminal.

### Before the presentation (do this the day before and again 15 minutes before)

1. Make sure no benchmark is running: `./tools/pause.sh` (prints "nothing running" if the GPU is free).
2. Start the demo and run the first example once, so the model is loaded and cached.
3. Keep the laptop plugged in.
4. If anything fails on the day, use the **Replay** tab (no GPU needed) and the screenshots in the slides.

### Demo script (about 4 minutes; verified results, 4-bit)

| Step | Tab | What to select | What it shows (AUROC on the clip) |
|---|---|---|---|
| 1 | Live | C-ShT 01_0136 · car on the walkway | baseline 50.0, improved 91.4; scroll to the gallery: the authors' images miss the car, ours show it |
| 2 | Live | C-ShT 01_0028 · running | baseline 50.0, improved 99.0 |
| 3 | Replay | set "Ped2 low light", event bicycle-skateboarding-car, video Test006, Show | baseline 21.8, improved 87.3 (stress test, 8-bit) |
| 4 | Replay | set "Ped2 noise", video Test004 | baseline 72.6, improved 100 |
| 5 | Live | C-ShT 01_0015 · skateboarding | 50.0 for both: an honest remaining failure; the crop is clear but the 4-bit model still answers 0 |

Each live clip takes about a minute. Other verified live examples: bicycle 01_0162 (50.0 to 100), motorcycle 10_0042
(77.0 to 100). The "Show segment" box switches the gallery to any segment; the table lists the model's reason for each.

You can also upload any video and type the events (comma separated). Clips with no labels show the curves and
images but no AUROC.

---

## 6. Report (PDF)

Source: `report/report.tex` (LaTeX), figures in `report/figures/`.

```bash
cd report
tectonic report.tex        # writes report/report.pdf (7 pages)
cd ..
```
Edit the text in `report.tex` with any editor and rebuild. All numbers in it come from `python -m tools.compare` and
the logs; if you change a number, check it against `results/comparison.md`.

---

## 7. Presentation (.pptx)

Source: `report/slides_src/build.js` (all slide text, layout and speaker notes); numbers for the charts are read
from `results/comparison.json`.

```bash
cd report/slides_src
node build.js              # writes report/slides.pptx (15 slides, with speaker notes)
cd ../..
```
You can also open `report/slides.pptx` in PowerPoint and edit it directly; but a later `node build.js` would
overwrite those edits, so pick one way.

Optional PDF copy of the slides (needs LibreOffice): `soffice --headless --convert-to pdf --outdir report report/slides.pptx`.

---

## 8. Packaging for submission

After any change to the code, report or slides, rebuild the zips:

```bash
./tools/package.sh code       # -> ../G22_AnyAnomaly_code.zip     (about 22 MB)
./tools/package.sh dataset    # -> ../G22_AnyAnomaly_dataset.zip  (about 230 MB; needs ~/datasets/ped2_*)
./tools/package.sh            # both
```

Check a zip before uploading:
```bash
mkdir -p /tmp/g22check && cd /tmp/g22check && unzip -q -o ~/Documents/CV_Project/G22_AnyAnomaly_code.zip
cd G22_AnyAnomaly_code && python -m pytest tests && python -m tools.compare
```
Expected: 5 passed, and the same table as in section 1.

Upload to GCR: code zip, dataset zip, `report/report.pdf`, `report/slides.pptx`.
Do not upload the old `G22_AnyAnomaly_submission.zip` (16 Nov) if it is still in the folder.

---

## 9. Where each course requirement is met

| Requirement | Where | Run / see |
|---|---|---|
| Baseline: core method of the paper, reproducible | `third_party/Paper-AnyAnomaly/` (unmodified), `core/run_benchmark.py`, `core/qwen_hf.py` | section 3, `--context authors` |
| End-to-end pipeline: data → preprocessing → inference → evaluation → demo | `tools/prepare_*.py`, `tools/make_stress.py` → `core/run_benchmark.py` → `tools/compare.py` → `demo/app.py` | sections 2-5 |
| Documented dataset with challenging / stress-test samples | `DATASET.md`, `data/splits.json`, dataset zip | section 2 |
| Systematic limitation tests (domain shift, illumination, noise, low resolution, precision, small objects, motion) | Ped2 (new data), Ped2 stress split, 4-bit runs, C-ShT subsets | section 4, report section 5 |
| Improvement that addresses the weakness | `core/object_context.py` | section 3, `--context tracked` |
| Quantitative + qualitative comparison, standard and failure sets, trade-offs | `tools/compare.py`, `tools/eval_context.sh`, `tools/detector_only.py`, `tools/make_figures.py` | section 4, report sections 8-9 |
| Live demo showing improved behaviour on failing cases | `demo/app.py` | section 5 |
| Reproducibility documentation | `README.md`, this guide, `configs/experiments.yaml`, unit tests, saved scores and logs | sections 1, 4 |
| Code / evaluation / inference scripts; training | inference and evaluation as above; no training (zero-shot method) | sections 3-4 |
| Config files, pretrained weights | `configs/experiments.yaml`; weights download automatically | section 1 |
| Report with all required sections | `report/report.pdf` | section 6 |
| Presentation (.pptx) | `report/slides.pptx` | section 7 |

---

## 10. Troubleshooting

| Problem | Fix |
|---|---|
| `CUDA out of memory` | Something else is using the GPU. `./tools/pause.sh` stops benchmarks; close any other demo instance. |
| A run was interrupted (reboot, crash) | Run the same command again; it resumes from its checkpoint (`<out_dir>/checkpoints/`). |
| Demo page loads but the gallery shows an error about paths | Frames must be under `~/datasets` (the folders the demo is allowed to read). |
| Demo is slow | 4-bit: about 1 minute per 240-frame clip. Use Replay for instant results. |
| `tools.detector_only` or `make_figures` fails with missing files | They need the video frames in `~/datasets` (section 2). |
| `node build.js` cannot find modules | Run `npm install` in `report/slides_src` first. |
| `tectonic` not found | Install it (section 1) or compile `report.tex` with any XeLaTeX installation. |
| Plots fail with a Tk / display error | Already handled (`MPLBACKEND=Agg` is set by the runner); if it appears elsewhere, run `export MPLBACKEND=Agg`. |
