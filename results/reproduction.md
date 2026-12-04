# C-Avenue reproduction: AnyAnomaly, Qwen2.5-VL-3B (4-bit NF4), RTX 5050 8GB

Frame-level micro AUROC. Paper reference: supplementary Table S4, Qwen2.5-VL-3B, C-Ave = 87.0 (mean over types).

| Type | Key frame only (no context) | Fixed paper weights 0.6/0.3/0.1, sigma 15 | Authors' default (grid search on test labels) | Non-zero key-frame scores |
|---|---|---|---|---|
| bicycle   | 99.3 | 99.6 | 100.0 | 48 / 12168 |
| running   | 73.5 | 81.7 | 84.8  | 1056 / 12168 |
| throwing  | 95.1 | 91.4 | 95.1  | 648 / 12168 |
| too_close | 50.0 | 52.9 | 53.1  | 0 / 12168 |
| dancing   | 63.6 | 58.3 | 69.1  | 336 / 12168 |
| **Mean**  | **76.3** | **76.8** | **80.4** | |
| Paper (Qwen 3B) | | | **87.0** | |

Notes
- Authors' code unmodified; only the vLLM backend swapped for 4-bit transformers (core/qwen_hf.py).
- "Authors' default" picks fusion weights and sigma on the test labels, so it is optimistic; the fixed-weight column is the honest number.
- too_close: the model never scored a single key frame above 0 for the keyword "too_close" (passed literally, as in the authors' config). This one type accounts for most of the gap to the paper.
- Excluding too_close, mean (authors' default) = 87.3.

## 8-bit run (LLM.int8, 4.7 GB VRAM, 4.0 FPS)
Same code, prompts and evaluation; only precision changes, from 4-bit NF4 to 8-bit, which is closer to the authors' bf16.
Image resolution was checked and matches the authors' setup (every image is below the pixel cap, so none is resized).

| Type | Key frame only | Fixed paper weights | Authors' default (grid search) | Non-zero key-frame scores |
|---|---|---|---|---|
| bicycle   | 99.9 | 99.9 | 100.0 | 120 / 12168 |
| running   | 87.9 | 86.3 | 88.0  | 1392 / 12168 |
| throwing  | 91.2 | 83.2 | 91.2  | 432 / 12168 |
| too_close | 50.0 | 61.7 | 63.7  | 0 / 12168 |
| dancing   | 64.1 | 52.6 | 64.1  | 312 / 12168 |
| **Mean**  | **78.6** | **76.8** | **81.4** | |

## Summary vs paper (C-Ave, Qwen2.5-VL-3B)

| Setting | C-Ave AUROC |
|---|---|
| Paper (bf16, vLLM, RTX 3090) | 87.0 |
| Ours, 8-bit, authors' default eval | 81.4 |
| Ours, 4-bit, authors' default eval | 80.4 |

- Higher precision moves the result toward the paper (+1.0 mean; too_close +10.6, running +3.2).
- too_close is still the gap: the key frame never scores above 0 even at 8-bit; its gain comes only from the
  position/temporal context images. Remaining gap is attributed to the remaining precision loss (bf16 does not fit 8 GB).

## Comparison with the paper's own "w/o context" number (Table S4, Qwen2.5-VL-3B)
| | w/o context | Full method |
|---|---|---|
| Paper (transformers) | 78.0 | 87.0 |
| Paper (vLLM) | 78.3 | 88.1 |
| Ours 4-bit | 76.3 | 80.4 |
| Ours 8-bit | 78.6 | 81.4 |

The base model reproduces (78.6 vs 78.0). The gap is entirely in what the context images add (+3 for us vs +9 in the paper),
concentrated in too_close and dancing, the two types where the paper's Table 2 ablation shows the temporal grid doing the work.
Results page: docs/reproduction.html

## New dataset, not in the paper: UCSD Ped2
Authors' unmodified script, multiple-keyword mode (keywords bicycle, skateboarding, car; segment score = max over keywords),
ShanghaiTech window sizes, official frame-level labels. 12 test videos, 2,010 frames (1,896 scored; the authors' loader
drops each video's last partial segment). 82% of test frames are anomalous.

| Precision | Key frame only | Fixed paper weights | Authors' default (grid search) | Non-zero scores key / pc / tc |
|---|---|---|---|---|
| 4-bit | 68.0 | 82.0 | 84.6 | 144 / 0 / 384 of 1896 |
| 8-bit | 87.6 | 84.4 | 87.6 | 1056 / 936 / 1488 of 1896 |

- Precision matters far more here than on Avenue (+19.6 key-frame-only): Ped2 is low-resolution grayscale with small objects.
- At 4-bit the position-context crop never scored above 0; at 8-bit all three channels respond.
- With 8-bit the context images add nothing over the key frame on Ped2 (87.6 both).

## C-ShT reproduction (ShanghaiTech, 11 types), 4-bit
107 official test videos (40,791 frames), collected from the two Kaggle parts and checked frame-for-frame against the
authors' labels (tools/prepare_shanghai.py). Each type runs over the 96 single-event videos, as in the authors' script.
Paper reference: Table S4, Qwen2.5-VL-3B, C-ShT = 89.0 w/o context, 90.2 full method.

| Type | Key frame only | Fixed paper weights | Authors' default (grid search) |
|---|---|---|---|
| car           | 68.1 | 72.6 | 76.1 |
| bicycle       | 74.6 | 80.6 | 85.0 |
| fighting      | 70.4 | 66.5 | 70.4 |
| throwing      | 97.7 | 90.7 | 97.7 |
| hand_truck    | 100.0 | 99.9 | 100.0 |
| running       | 57.9 | 58.0 | 58.9 |
| skateboarding | 50.0 | 49.8 | 50.0 |
| falling       | 87.0 | 86.9 | 87.0 |
| jumping       | 92.1 | 92.0 | 92.3 |
| loitering     | 48.6 | 42.3 | 50.0 |
| motorcycle    | 76.2 | 77.1 | 79.0 |
| **Mean**      | **74.8** | **74.2** | **76.9** |
| Paper (Qwen 3B) | 89.0 | | 90.2 |

- Unlike C-Avenue, the base model does not reproduce here (74.8 vs 89.0); the gap is spread over several types, not one.
- skateboarding: key-frame and position-context scores are 0 on all 36,288 frames (the same blind spot as too_close on Avenue).
- loitering and running are events defined over time; single key frames score them near or below chance.
- Context adds +2.1 (default eval) vs +1.2 in the paper; with fixed weights it adds nothing (-0.6).
- Only 4-bit was run (about 11h). On Avenue 8-bit raised the key-frame mean by +2.3 and on Ped2 by +19.6, so precision
  is the most likely main cause; an 8-bit C-ShT run would take about 30h.
