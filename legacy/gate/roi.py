"""Perimeter ROI: a polygon in normalised [0, 1] image coordinates, so one file works at any resolution.

JSON format: {"polygon": [[x, y], ...]}
"""
import json

import cv2
import numpy as np


class ROI:
    def __init__(self, polygon):
        if len(polygon) < 3:
            raise ValueError("ROI polygon needs at least 3 points")
        self.polygon = np.asarray(polygon, dtype=np.float32)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            return cls(json.load(f)["polygon"])

    def save(self, path):
        with open(path, "w") as f:
            json.dump({"polygon": self.polygon.tolist()}, f)

    def contains(self, x, y, width, height):
        """True if pixel (x, y) in a width x height frame is inside or on the polygon."""
        return cv2.pointPolygonTest(self.polygon, (x / width, y / height), False) >= 0

    def mask(self, width, height):
        m = np.zeros((height, width), np.uint8)
        pts = np.round(self.polygon * [width, height]).astype(np.int32)
        cv2.fillPoly(m, [pts], 255)
        return m
