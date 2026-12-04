"""Intrusion gate: YOLO + ByteTrack, then "is a tracked person or vehicle inside the perimeter?".

A segment passes the gate when one track has its box bottom-centre (the
footpoint) inside the ROI for at least k frames of the segment. Segments that
fail never reach the LVLM. Idea after TrajVAD: tracked boxes, not raw pixels,
carry the signal, so wind, rain, shadows and animals are dropped up front.
"""
import time

import cv2
from ultralytics import YOLO

# COCO ids. Animals (dog 16, cat 15, bird 14) are deliberately excluded.
GATE_CLASSES = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 7: "truck"}


class TrackerGate:
    def __init__(self, model="yolo11n.pt", conf=0.4, k=8):
        self.model = YOLO(model)
        self.conf = conf
        self.k = k

    def track(self, frame_paths):
        """Per-frame detections: list of [{"id", "cls", "conf", "box": [x1, y1, x2, y2]}], plus seconds taken."""
        t0 = time.perf_counter()
        self.model.predictor = None  # fresh tracker state per video
        tracks = []
        for p in frame_paths:
            r = self.model.track(
                cv2.imread(p), persist=True, tracker="bytetrack.yaml",
                conf=self.conf, classes=list(GATE_CLASSES), verbose=False,
            )[0]
            frame = []
            if r.boxes.id is not None:
                for tid, c, cf, b in zip(r.boxes.id.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist(), r.boxes.xyxy.tolist()):
                    frame.append({"id": int(tid), "cls": GATE_CLASSES[int(c)], "conf": float(cf), "box": b})
            tracks.append(frame)
        return tracks, time.perf_counter() - t0

    def check_segment(self, seg_tracks, roi, width, height):
        """Returns (passes, info). seg_tracks: the per-frame detections of one segment."""
        inside = {}
        for frame in seg_tracks:
            for d in frame:
                x1, y1, x2, y2 = d["box"]
                if roi.contains((x1 + x2) / 2, y2, width, height):
                    inside.setdefault(d["id"], [0, d["cls"]])[0] += 1
        intruders = {tid: cls for tid, (n, cls) in inside.items() if n >= self.k}
        return bool(intruders), {"intruders": intruders, "frames_inside": {t: n for t, (n, _) in inside.items()}}
