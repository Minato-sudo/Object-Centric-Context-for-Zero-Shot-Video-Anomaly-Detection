# Dataset description

Group G-22 (Muhammad Talha Arshad, i232548; Zain Shahid, i232582; Sanaullah Farooqi, i232594), Computer Vision, Fall 2026. Project: AnyAnomaly (WACV 2026), reproduced and improved with
object-centric context images.

The method is **zero-shot**: nothing is trained or fine-tuned, so all data below is **evaluation data**. The
pretrained models (Qwen2.5-VL-3B-Instruct, CLIP ViT-B/32, YOLO11m) download automatically on first use.

## 1. Data sources

| Set | Source | Used for | Redistributed by us? |
|---|---|---|---|
| **C-ShT** (ShanghaiTech Campus test set + the AnyAnomaly authors' per-event labels) | Frames: ShanghaiTech Campus [Liu et al., CVPR 2018], obtained from the Kaggle mirrors `nikanvasei/shanghaitech-campus-dataset-test` and `nikanvasei/shanghaitech-campus-dataset`. Labels: `third_party/Paper-AnyAnomaly/ground_truth/` (AnyAnomaly authors) | standard benchmark (paper's) | no, download link only |
| **C-Avenue** (CUHK Avenue test set + authors' labels) | Frames: `avenue.zip` from the AnyAnomaly authors' README (CUHK Avenue [Lu et al., ICCV 2013]). Labels: authors' `ground_truth/` | standard benchmark (paper's), reproduction only | no, download link only |
| **UCSD Ped2** | http://www.svcl.ucsd.edu/projects/anomaly/UCSD_Anomaly_Dataset.tar.gz [Mahadevan et al., CVPR 2010] | **new dataset, not used in the paper** | no (labels converted by us are included) |
| **Ped2 stress-test split** (low light, noise, low resolution) | made by us from UCSD Ped2 with `tools/make_stress.py` | failure-case / stress tests | yes: `G22_AnyAnomaly_dataset.zip` |

The ShanghaiTech Kaggle copy is a third-party mirror. We used it only for the frames and verified every one of
the 107 official test videos against the authors' labels (frame counts), see section 3.

## 2. Size and format

| Set | Test videos | Frames | Resolution | Events / labels |
|---|---|---|---|---|
| C-ShT | 107 (96 single-event videos per event run, as in the authors' script) | 40,791 | 856 x 480, colour | 11 events: car, bicycle, motorcycle, skateboarding, hand truck, running, loitering, fighting, falling, jumping, throwing |
| C-Avenue | 21 | 12,168 scored per event in our runs | 640 x 360, colour | 5 events: too close, bicycle, throwing, running, dancing |
| UCSD Ped2 | 12 | 2,010 (82% anomalous) | 360 x 240, grayscale (stored as RGB JPEG) | non-pedestrians on a walkway: bicycle, skateboard, small vehicle (one official label, all kinds) |
| Ped2 stress split | 3 conditions x 12 | 3 x 2,010 | 360 x 240 | same labels as Ped2 |

Layout on disk, the one the authors' code reads:

```
~/datasets/shanghai/testing/<video>/<frame>.jpg         e.g. 01_0014/000.jpg
~/datasets/avenue/testing/frames/<video>/<frame>.jpg
~/datasets/ped2/testing/Test001/000.jpg ...
~/datasets/ped2_{lowlight,noise,lowres}/testing/Test001/000.jpg ...
```

Labels are frame-level 0/1 arrays in HDF5, one key per video (`c-<dataset>_labels/<dataset>_<event>_label.h5`,
or `m_<dataset>_<events>_label.h5` for multi-keyword runs), plus a JSON list of the videos per event
(`c-<dataset>.json`, `c-<dataset>-multiple.json`). Ped2 and the stress split use the same format, in
`ground_truth_extra/`.

## 3. Preprocessing

No resizing, cropping or normalisation is applied to the stored frames; the method's own steps (CLIP key-frame
selection, the authors' 240 x 240 resize for their context images, Qwen's image processor) run at inference time.

- **ShanghaiTech** (`tools/prepare_shanghai.py`): the Kaggle mirrors re-split the data, so the 107 official
  test videos are spread over two downloads mixed with renamed training videos. The script selects the videos
  named in the authors' C-ShT labels, checks that each one's frame count equals its label length (107 videos,
  40,791 frames, all matching) and moves them into the layout above.
- **UCSD Ped2** (`tools/prepare_ped2.py`): converts the 12 test videos from TIFF to JPEG, parses the official
  frame-level labels from `UCSDped2.m` (`gt_frame = [61:180]`, 1-based inclusive) into the HDF5 format, and
  writes the video lists. Ped2's labels do not say which kind of anomaly occurs, so it is evaluated in the
  authors' multiple-keyword mode with keywords `bicycle, skateboarding, car` (each segment takes the maximum).
- **Stress split** (`tools/make_stress.py`, deterministic, seed 0): degraded copies of the Ped2 test frames;
  labels copied unchanged.
- **Segmentation**: the authors' loader cuts each video into 24-frame segments and drops the last partial one
  (Ped2: 1,896 of 2,010 frames are scored), for baseline and improved system alike.

## 4. Challenging subsets curated to expose the baseline's limits

The subsets are defined in `data/splits.json`; `python -m tools.compare` evaluates both systems on each.

| Subset | What it isolates | Why it is hard for the baseline |
|---|---|---|
| **C-ShT small objects**: car, bicycle, motorcycle, skateboarding | small or distant objects in a wide 856 x 480 view | the baseline's context images come from the frame shrunk to 240 x 240, where these objects are a few pixels wide; skateboarding scored 0 on all 36,288 frames |
| **C-ShT motion events**: running, loitering, fighting | events defined by movement over time | a single key frame cannot show speed or staying in place; baseline at or below chance |
| **C-ShT other events**: falling, jumping, throwing, hand truck | control group | baseline already strong; checks that the change does no harm |
| **UCSD Ped2** (whole set) | domain shift: new camera, grayscale, low resolution, top-down view | not seen by the authors; context step added nothing on it |
| **Ped2 at 4-bit** | low model precision (quantization needed on an 8 GB GPU) | key frame alone drops to 68.0 |
| **Ped2 low light** | night-time camera: gamma 2.0, brightness x0.5, sensor noise sigma 4 | dark, low-contrast objects |
| **Ped2 noise** | heavy sensor or compression noise: Gaussian sigma 25 (0-255) | texture destroyed, CLIP attention and detector both disturbed |
| **Ped2 low resolution** | distant or cheap camera: 3x downscaled to 120 x 80, upscaled back | objects become blobs |

No augmentation is used: the method is not trained, and the improvement is a change to the inference pipeline,
evaluated on these fixed sets.

## 5. Ethical and legal considerations

- All three source datasets are public research benchmarks released for academic use; we use them for
  non-commercial coursework only and cite them (report references). The ShanghaiTech frames came from a
  third-party Kaggle mirror, which we disclose here; the frames are identical in count to the official release.
- The footage shows people in public campus spaces. We do not identify anyone, do not run face recognition, and
  do not store anything beyond the published frames, detector boxes (`results/tracks/`) and anomaly scores.
- We redistribute only what we created: the Ped2 labels converted to HDF5, the stress-test frames derived from
  UCSD Ped2 (for grading convenience; they can also be regenerated with one command), the evaluation splits,
  and our results. Raw benchmark frames must be downloaded from their sources.
- Anomaly detection on surveillance video can be misused for intrusive monitoring. The system flags events a
  user describes in text; it should be used with human review, and its error rates (reported per subset) mean
  it must not be the sole basis for decisions about people.
