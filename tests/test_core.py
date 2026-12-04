"""Fast checks of the improved system's crop and matching rules and of the evaluation (no GPU, no data).

    python -m pytest tests
"""
import numpy as np

from core.object_context import MIN_SIDE, class_matches, square, with_rider
from tools.compare import auc


def test_square_is_centred_and_twice_the_object():
    left, top, right, bottom = square((100, 100, 140, 120), 856, 480)
    assert right - left == bottom - top == 80          # 2 x the longer side (40)
    assert (left + right) / 2 == 120 and (top + bottom) / 2 == 110


def test_square_is_clamped_to_the_frame():
    left, top, right, bottom = square((0, 0, 10, 10), 360, 240)
    assert (left, top) == (0, 0) and right - left == MIN_SIDE
    left, top, right, bottom = square((300, 200, 360, 240), 360, 240)
    assert right <= 360 and bottom <= 240


def test_keyword_names_detector_class():
    assert class_matches("skateboarding", "skateboard")
    assert class_matches("bicycle", "bicycle")
    assert class_matches("hand_truck", "truck")
    assert not class_matches("running", "person")
    assert not class_matches("car", "cat")


def test_rider_is_merged_only_when_it_covers_the_bike():
    bike = [1, "bicycle", 0.9, 100, 100, 140, 130]
    rider = [2, "person", 0.9, 105, 60, 135, 125]          # covers most of the bike
    passer = [3, "person", 0.9, 135, 60, 170, 135]         # brushes its edge
    assert with_rider(bike, [bike, rider]) == [100, 60, 140, 130]
    assert with_rider(bike, [bike, passer]) == [100, 100, 140, 130]


def test_auc_matches_perfect_and_random_scores():
    y = np.r_[np.zeros(200), np.ones(100), np.zeros(200)]
    assert auc(y.copy(), y, 1) > 0.99
    assert abs(auc(np.full_like(y, 0.5), y, 15) - 0.5) < 1e-9
