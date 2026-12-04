"""System A: classic motion alarm. MOG2 background subtraction; a segment's score
is the largest fraction of the ROI covered by foreground in any of its frames."""
import time

import cv2
import numpy as np


def mog2_segment_scores(frame_paths, roi, seg_len=24, warmup=25):
    sub = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=16, detectShadows=True)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    t0 = time.perf_counter()
    mask, area, fractions = None, None, []
    for i, p in enumerate(frame_paths):
        img = cv2.imread(p)
        if mask is None:
            mask = roi.mask(img.shape[1], img.shape[0])
            area = max(int(np.count_nonzero(mask)), 1)
        fg = sub.apply(img)
        fg = cv2.morphologyEx((fg == 255).astype(np.uint8), cv2.MORPH_OPEN, kernel)  # 127 = shadow
        # The model needs a few frames to learn the background; score them 0.
        fractions.append(0.0 if i < warmup else np.count_nonzero(fg & (mask > 0)) / area)
    n = len(frame_paths) // seg_len
    scores = [max(fractions[s * seg_len:(s + 1) * seg_len]) for s in range(n)]
    return scores, time.perf_counter() - t0
