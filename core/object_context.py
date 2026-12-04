"""Object-centric context images for AnyAnomaly, from a detector and tracker.

Replaces the authors' context_generation(). Key-frame selection, prompts, scoring and
evaluation stay theirs; only the two context images change:

  position context  authors: the 240x240-resized key frame, masked by WinCLIP attention
                    ours:    a full-resolution crop around the tracked object that best
                             matches the keyword (CLIP), upscaled to 448x448
  temporal context  authors: the same 40-120px window (of the 240x240 frame) in the four
                             key frames, as a 2x2 grid of 112px tiles
                    ours:    one fixed window covering that object's track over the four
                             key frames, so its movement shows, as a 2x2 grid of 224px tiles

Segments where the detector finds nothing fall back to the authors' images.
Tracks come from YOLO11 + ByteTrack over each whole video and are cached as JSON.
"""
import glob
import json
import os
from pathlib import Path

import clip
import numpy as np
import torch
from PIL import Image

OUT = 448            # side of the position-context image and of the 2x2 grid
MARGIN = 2.0         # crop side = MARGIN x the box's longer side, so the surroundings show
MIN_SIDE = 64        # smallest crop, in original pixels
DET_MODEL = "yolo11m.pt"
DET_CONF = 0.25
DET_IMGSZ = 960      # ShanghaiTech people are often 20-40px tall; 640 misses some


class TrackCache:
    """frame path -> list of (track_id, class_name, conf, x1, y1, x2, y2)."""

    def __init__(self, cache_dir):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.model = None
        self.frames = {}      # frame path -> detections
        self.index = {}       # frame path -> (video dir, frame index)
        self.video_frames = {}  # video dir -> sorted frame paths

    def _track_video(self, video_dir):
        from ultralytics import YOLO

        if self.model is None:
            self.model = YOLO(DET_MODEL)
        out = {}
        # Frames go in one at a time with persist=True: given a folder, Ultralytics treats each
        # image as a new source and resets ByteTrack on every frame. Reset once per video instead.
        if getattr(self.model, "predictor", None) is not None and getattr(self.model.predictor, "trackers", None):
            for tr in self.model.predictor.trackers:
                tr.reset()
        for f in sorted(glob.glob(os.path.join(video_dir, "*.jpg"))):
            r = self.model.track(source=f, persist=True, tracker="bytetrack.yaml",
                                 conf=DET_CONF, imgsz=DET_IMGSZ, verbose=False)[0]
            dets = []
            if r.boxes is not None and r.boxes.id is not None:
                for tid, c, conf, xyxy in zip(r.boxes.id.tolist(), r.boxes.cls.tolist(),
                                              r.boxes.conf.tolist(), r.boxes.xyxy.tolist()):
                    dets.append([int(tid), r.names[int(c)], round(conf, 3), *[round(v, 1) for v in xyxy]])
            out[os.path.basename(r.path)] = dets
        return out

    def load_video(self, video_dir):
        video_dir = os.path.normpath(video_dir)
        if video_dir in self.video_frames:
            return
        f = self.cache_dir / ("_".join(Path(video_dir).parts[-3:]) + ".json")
        if f.exists():
            per_frame = json.loads(f.read_text())
        else:
            per_frame = self._track_video(video_dir)
            f.write_text(json.dumps(per_frame))
        names = sorted(per_frame)
        paths = [os.path.join(video_dir, n) for n in names]
        self.video_frames[video_dir] = paths
        for i, p in enumerate(paths):
            self.frames[p] = per_frame[os.path.basename(p)]
            self.index[p] = (video_dir, i)

    def dets(self, path):
        path = os.path.normpath(path)
        self.load_video(os.path.dirname(path))
        return self.frames.get(path, [])

    def box_near(self, path, tid, max_gap=12):
        """(detection, all detections of that frame) for the track in this frame, or in the nearest frame within max_gap."""
        path = os.path.normpath(path)
        video, i = self.index[path]
        frames = self.video_frames[video]
        for d in range(max_gap + 1):
            for j in (i - d, i + d):
                if 0 <= j < len(frames):
                    for det in self.frames[frames[j]]:
                        if det[0] == tid:
                            return det, self.frames[frames[j]]
        return None


def square(box, w, h, side=None):
    """Square crop centred on box, MARGIN x its longer side unless side is given, clamped to the frame."""
    x1, y1, x2, y2 = box
    side = side or max(x2 - x1, y2 - y1) * MARGIN
    side = min(max(side, MIN_SIDE), w, h)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    left = int(round(min(max(cx - side / 2, 0), w - side)))
    top = int(round(min(max(cy - side / 2, 0), h - side)))
    return left, top, left + int(side), top + int(side)


def class_matches(keyword, cls):
    """'skateboarding' -> skateboard, 'bicycle' -> bicycle: the keyword names a detector class."""
    k, c = keyword.lower().replace("_", " "), cls.lower()
    return c in k.split() or k.startswith(c) or c.startswith(k)


def with_rider(det, dets):
    """A bicycle, skateboard or motorcycle box grown to include its rider: a person box that
    covers at least a third of it (a pedestrian merely brushing past does not count)."""
    x1, y1, x2, y2 = box = det[3:]
    if det[1] == "person":
        return list(box)
    area = max((x2 - x1) * (y2 - y1), 1)
    for d in dets:
        if d[1] != "person":
            continue
        ix = min(x2, d[5]) - max(x1, d[3])
        iy = min(y2, d[6]) - max(y1, d[4])
        if ix > 0 and iy > 0 and ix * iy / area > 0.33:
            box = [min(box[0], d[3]), min(box[1], d[4]), max(box[2], d[5]), max(box[3], d[6])]
    return list(box)


class ObjectContext:
    def __init__(self, cache_dir, clip_model, preprocess, device):
        self.tracks = TrackCache(cache_dir)
        self.clip_model, self.preprocess, self.device = clip_model, preprocess, device
        self.text_cache = {}
        self.used = self.fallback = 0

    def _text(self, keyword):
        if keyword not in self.text_cache:
            with torch.no_grad():
                t = self.clip_model.encode_text(clip.tokenize([keyword]).to(self.device)).float()
            self.text_cache[keyword] = t / t.norm(dim=-1, keepdim=True)
        return self.text_cache[keyword]

    def _box(self, path, tid):
        """The track's box (with its rider) in this frame or the nearest frame that has it."""
        hit = self.tracks.box_near(path, tid)
        return None if hit is None else with_rider(hit[0], hit[1])

    def _pick_track(self, key_paths, keyword):
        """Objects seen in the key frames; those of a class the keyword names, if any, else all.
        Among them, the one whose crop CLIP matches best with the keyword."""
        cands = [(p, d) for p in key_paths for d in self.tracks.dets(p)]
        named = [(p, d) for p, d in cands if class_matches(keyword, d[1])]
        cands = named or cands
        if not cands:
            return None
        crops, imgs = [], {}
        for p, d in cands:
            img = imgs.setdefault(p, Image.open(p).convert("RGB"))
            crops.append(self.preprocess(img.crop(square(with_rider(d, self.tracks.dets(p)), *img.size))))
        with torch.no_grad():
            f = self.clip_model.encode_image(torch.stack(crops).to(self.device)).float()
            f = f / f.norm(dim=-1, keepdim=True)
            sim = (f @ self._text(keyword).T).squeeze(1).cpu().numpy()
        best = {}
        for (_, d), s in zip(cands, sim):
            best[d[0]] = max(best.get(d[0], -1), s)
        return max(best, key=best.get)

    def build(self, main_key, key_images, keyword):
        """(position image, grid image) or None when no object was detected in the key frames."""
        tid = self._pick_track([main_key] + list(key_images), keyword)
        if tid is None:
            self.fallback += 1
            return None
        self.used += 1

        img = Image.open(main_key).convert("RGB")
        w, h = img.size
        boxes = [self._box(p, tid) for p in key_images]
        main = self._box(main_key, tid) or next(b for b in boxes if b is not None)
        pos = img.crop(square(main, w, h)).resize((OUT, OUT), Image.BICUBIC)

        # The grid follows the object at one fixed zoom, so its pose and size stay comparable.
        boxes = [b or main for b in boxes]
        side = max(max(b[2] - b[0], b[3] - b[1]) for b in boxes) * MARGIN
        tile = OUT // 2
        grid = Image.new("RGB", (OUT, OUT))
        for i, (p, b) in enumerate(zip(key_images[:4], boxes)):
            t = Image.open(p).convert("RGB").crop(square(b, w, h, side)).resize((tile, tile), Image.BICUBIC)
            grid.paste(t, ((i % 2) * tile, (i // 2) * tile))
        return pos, grid


def install(vad_module, cache_dir):
    """Swap the authors' context_generation for the object-centric one, keeping theirs as fallback."""
    state = {}

    def context_generation(cfg, kfs, images, keyword, k_i, text_embedding, clip_model, device):
        if "ctx" not in state:
            state["ctx"] = ObjectContext(cache_dir, clip_model, kfs.preprocess, device)
        ctx = state["ctx"]
        key_indice = kfs.call_function(images, keyword)  # the authors' key-frame selection, unchanged
        main_key = images[key_indice[0]]
        key_images = [images[idx] for idx in key_indice[1:]]
        out = ctx.build(main_key, key_images, keyword)
        if (ctx.used + ctx.fallback) % 500 == 0:
            print(f"object context: {ctx.used} segments from tracks, {ctx.fallback} fell back to the authors' images")
        if out is None:  # the authors' two context images, as in their context_generation()
            wa = vad_module.winclip_attention(cfg, main_key, text_embedding, clip_model, device,
                                              cfg.class_adaption, cfg.type_ids[k_i])
            return main_key, wa, vad_module.grid_generation(cfg, key_images, keyword, clip_model, device)
        return main_key, out[0], out[1]

    vad_module.context_generation = context_generation
    return state
