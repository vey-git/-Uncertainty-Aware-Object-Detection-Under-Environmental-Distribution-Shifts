"""Tests for uncertainty/metrics.py. Each expected value is worked out by hand (Table 3.5)."""
import pytest

from uncertainty.metrics import (auroc, box_iou, expected_calibration_error,
                                 match_detections, spearman_rho)


# Box matching -------------------------------------------------------------------------

def test_half_width_overlap_gives_iou_of_one_third():
    # Two 10x10 boxes, the second shifted right by 5: overlap 5x10 = 50, union 100 + 100 - 50 = 150.
    assert box_iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(1 / 3)


def test_iou_of_one_third_is_marked_wrong():
    correct = match_detections([(5, 0, 15, 10)], [0], [0.9], [(0, 0, 10, 10)], [0])
    assert correct.tolist() == [False]


def test_identical_box_of_the_same_class_is_correct():
    correct = match_detections([(0, 0, 10, 10)], [0], [0.9], [(0, 0, 10, 10)], [0])
    assert correct.tolist() == [True]


def test_right_box_but_wrong_class_is_wrong():
    correct = match_detections([(0, 0, 10, 10)], [1], [0.9], [(0, 0, 10, 10)], [0])
    assert correct.tolist() == [False]


def test_second_box_on_the_same_weapon_is_wrong():
    # Only the more confident of two boxes on one weapon can be correct.
    correct = match_detections([(0, 0, 10, 10), (0, 0, 10, 10)], [0, 0], [0.6, 0.9],
                               [(0, 0, 10, 10)], [0])
    assert correct.tolist() == [False, True]


# ECE ----------------------------------------------------------------------------------

def test_ece_is_zero_when_confidence_matches_accuracy():
    # Ten predictions at 0.8 confidence, eight of them correct: 80% confident, 80% right.
    assert expected_calibration_error([0.8] * 10, [1] * 8 + [0] * 2) == pytest.approx(0.0)


def test_ece_measures_overconfidence():
    # Ten predictions at 0.9 confidence, only five correct: a gap of 0.9 - 0.5 = 0.4.
    assert expected_calibration_error([0.9] * 10, [1] * 5 + [0] * 5) == pytest.approx(0.4)


# AUROC --------------------------------------------------------------------------------

def test_auroc_is_one_when_every_wrong_detection_is_more_uncertain():
    uncertainty = [0.1, 0.2, 0.3, 0.7, 0.8, 0.9]
    wrong = [False, False, False, True, True, True]
    assert auroc(uncertainty, wrong) == pytest.approx(1.0)


def test_auroc_is_half_when_all_scores_are_equal():
    assert auroc([0.5] * 6, [False, False, False, True, True, True]) == pytest.approx(0.5)


# Spearman's rho -----------------------------------------------------------------------

def test_spearman_is_minus_one_when_map_falls_with_severity():
    severity = [0, 1, 2, 3, 4, 5]
    map50 = [0.90, 0.82, 0.70, 0.55, 0.41, 0.30]
    assert spearman_rho(severity, map50) == pytest.approx(-1.0)
