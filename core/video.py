"""Video to frame folders, in the layout the authors' code reads (sorted *.jpg)."""
import glob
import json
import os

import cv2


def extract_frames(video_path, out_dir, max_width=640):
    """Writes out_dir/0000.jpg... once and returns (frame_paths, fps). Reuses a finished extraction."""
    meta_path = os.path.join(out_dir, "meta.json")
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            fps = json.load(f)["fps"]
        return sorted(glob.glob(os.path.join(out_dir, "*.jpg"))), fps

    os.makedirs(out_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        if w > max_width:
            frame = cv2.resize(frame, (max_width, round(h * max_width / w)), interpolation=cv2.INTER_AREA)
        cv2.imwrite(os.path.join(out_dir, f"{i:05d}.jpg"), frame)
        i += 1
    cap.release()
    if i == 0:
        raise ValueError(f"no frames decoded from {video_path}")
    with open(meta_path, "w") as f:
        json.dump({"fps": fps, "frames": i, "source": os.path.abspath(video_path)}, f)
    return sorted(glob.glob(os.path.join(out_dir, "*.jpg"))), fps


def segments(frame_paths, length=24):
    """Non-overlapping segments, as in the authors' clip_path_loader (the tail shorter than `length` is dropped)."""
    return [frame_paths[i:i + length] for i in range(0, len(frame_paths) - length + 1, length)]
