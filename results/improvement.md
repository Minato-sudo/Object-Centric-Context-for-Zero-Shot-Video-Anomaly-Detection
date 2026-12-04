# Improvement: object-centric context from a detector and tracker

Code: `core/object_context.py`, enabled with `python -m core.run_benchmark ... --context tracked`.

## Why
The reproduction showed the weak part of AnyAnomaly with a small model is the context step:
- C-Avenue: the base model matches the paper (78.6 vs 78.0) but the context images add +3 instead of +9.
- C-ShT: the failing types are small objects (skateboarding: 0 on every frame) and events
  that need motion (running, loitering).
- The authors build both context images from the key frame squashed to 240x240: position context is that
  image masked by WinCLIP attention, temporal context tiles one 40-120px window of it into 112px cells.
  On 856x480 ShanghaiTech frames a distant person is a few pixels in these images.

## What changes
Only the two context images. Key-frame selection, prompts, model, fusion weights and evaluation stay the authors'.
1. YOLO11m + ByteTrack track every object through each test video (cached in `results/tracks`).
2. For each segment and keyword, pick the tracked object: objects of a class the keyword names
   (skateboarding -> skateboard, bicycle, car, motorcycle) if present, otherwise all; the best CLIP match wins.
   A bicycle, skateboard or motorcycle box is grown to include its rider.
3. Position context: full-resolution crop around that object (2x its size), upscaled to 448x448.
4. Temporal context: the same object followed through the four key frames at one fixed zoom, 2x2 grid of 224px tiles.
5. Segments with no detection fall back to the authors' images.

## UCSD Ped2 (not in the paper), keywords bicycle / skateboarding / car

| Precision | Context | Key frame only | Fixed weights 0.6/0.3/0.1 | Authors' default eval |
|---|---|---|---|---|
| 4-bit | authors' | 68.0 | 82.0 | 84.6 |
| 4-bit | ours (tracked) | 68.0* | 84.3 | 87.0 |
| 8-bit | authors' | 87.6 | 84.4 | 87.6 |
| 8-bit | ours (tracked) | 87.6* | **91.5** | **93.2** |

\* Same key-frame scores as the baseline: the tracked rows combine the baseline's key-frame scores with the new
context scores, so the difference is the context images alone. A full re-run gives 83.3 / 87.0 (4-bit) and
91.2 / 93.1 (8-bit); its key-frame scores move (58.6 and 84.6) because the three images are scored as one batch: a Ped2 frame
(360x240) is about 117 image tokens, fewer than the 256 of a 448px context image, so the key-frame prompt gets
padded. On ShanghaiTech (856x480, about 500 tokens) the key frame is the longest prompt and is never padded, and its
scores came out bit-identical to the baseline's.

- With the authors' images the context step added nothing at 8-bit (87.6 -> 87.6 default, and it lowered the fixed-weight
  score to 84.4). With object-centric images it adds +5.6 (default) and +7.1 over the fixed-weight baseline.
- At 4-bit the position-context crop went from 0 non-zero scores (authors') to 576 of 1896 frames.

## C-ShT (4-bit), all 11 types
`results/benchmark_tracked`; fixed-weight and hybrid scores from `tools/eval_context.sh`. Key-frame scores are
bit-identical to the baseline on every type, so the full tracked run is already the hybrid: every change below
comes from the context images.

| Type | Key only | Fixed: authors' | Fixed: ours | Default: authors' | Default: ours |
|---|---|---|---|---|---|
| car | 68.1 | 72.6 | **91.0** | 76.1 | **94.1** |
| bicycle | 74.6 | 80.6 | **93.0** | 85.0 | **96.2** |
| motorcycle | 76.2 | 77.1 | **94.8** | 79.0 | **98.4** |
| skateboarding | 50.0 | 49.8 | **61.7** | 50.0 | **63.2** |
| loitering | 48.6 | 42.3 | **64.1** | 50.0 | **76.4** |
| running | 57.9 | 58.0 | **69.8** | 58.9 | **72.6** |
| falling | 87.0 | 86.9 | **97.7** | 87.0 | **99.2** |
| fighting | 70.4 | 66.5 | 67.9 | 70.4 | 70.4 |
| jumping | 92.1 | 92.0 | 91.9 | 92.3 | 93.4 |
| throwing | 97.7 | 90.7 | 99.4 | 97.7 | 99.4 |
| hand_truck | 100.0 | 99.9 | 100.0 | 100.0 | 100.0 |
| **Mean** | **74.8** | **74.2** | **84.6** | **76.9** | **87.6** |

- Without tuning on test labels (fixed weights) the mean goes from 74.2 to 84.6 (+10.4); with the authors'
  evaluation from 76.9 to 87.6 (+10.7). The paper reports 90.2 with the full-precision 3B model.
- The biggest gains are the small-object types (car, bicycle, motorcycle +12 to +18 fixed) and two types that
  needed motion and scored at chance before (loitering +21.8, running +11.8).
- Fighting is unchanged and jumping/throwing/hand_truck were already near the ceiling.
- Skateboarding stays weak (61.7): the key-frame and position-context scores remain 0 everywhere; only the
  temporal grid fires.

## Ablation: the detector alone (`python -m tools.detector_only shtech results/benchmark_tracked`)
Each frame scored by the top YOLO confidence of the class the keyword names, same smoothing and AUROC; no LVLM.
"Fires in anomaly": of the frames where our position / temporal context score is non-zero, the share that are
labelled anomalous (compare with the anomaly rate).

| Type | Detector only | Ours, fixed | Ours, default | Position ctx fires in anomaly | Temporal ctx fires in anomaly | Anomaly rate |
|---|---|---|---|---|---|---|
| car | 85.9 | 91.0 | 94.1 | 74% of 672 | 50% of 1128 | 4.0% |
| bicycle | 96.7 | 93.0 | 96.2 | 92% of 2064 | 93% of 3000 | 14.1% |
| motorcycle | 97.2 | 94.8 | 98.4 | 98% of 480 | 84% of 792 | 3.7% |
| skateboarding | **78.7** | 61.7 | 63.2 | never | 88% of 192 | 3.8% |
| hand_truck (COCO "truck") | 48.4 | 100.0 | 100.0 | 44% of 216 | 65% of 408 | 0.8% |
| running | no class | 69.8 | 72.6 | 31% of 864 | 18% of 1032 | 4.7% |
| loitering | no class | 64.1 | 76.4 | 0% of 168 | 2% of 4128 | 0.9% |
| falling | no class | 97.7 | 99.2 | 46% of 312 | 17% of 144 | 1.3% |
| jumping | no class | 91.9 | 93.4 | 36% of 600 | 20% of 840 | 1.5% |
| Ped2, 8-bit (bicycle-skateboarding-car) | 88.3 | 91.5 | 93.2 | 99.5% of 1248 | 95% of 1440 | 82.1% |

What this says:
- For anomalies that are a detector class, a detector alone is a strong baseline: it matches our method on
  bicycle and motorcycle and beats it on skateboarding (78.7 vs 61.7), where the 4-bit LVLM still says 0 on most
  crops. Our method is ahead on car (+5 to +8) and on Ped2 (+3.2 fixed, +4.9 default).
- The value of the LVLM is that it is not tied to a class list: hand truck has no detector class (COCO "truck"
  gives 48.4, chance level) and running, falling and jumping have no class at all. There the context scores fire
  far more often on anomalous frames than on normal ones (lift over the base rate: running 3.8-6.5x, jumping
  14-24x, falling 13-36x, hand truck 55-80x), so their gains are real signal.
- Loitering is the weakest case. The position crop never fires on a loitering frame; the temporal grid fires on
  26% of loitering frames and 11% of normal frames (lift 2.3x). The gain is real but small: with almost no
  smoothing (sigma 1) AUC goes 48.1 -> 56.6, and the paper's sigma 15 stretches it to 64.1 because loitering
  events are long. We do not count it as a demonstrated improvement; loitering needs minutes of history that
  four key frames from one 24-frame segment cannot show.
