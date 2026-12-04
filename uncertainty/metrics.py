"""
Metrics for judging detections and their uncertainty (Table 3.4 of the progress report).

    box_iou                     how much two boxes overlap: 0 = not at all, 1 = identical
    match_detections            marks each detection correct or wrong against the labelled boxes
    expected_calibration_error  gap between how confident the model is and how often it is right (ECE)
    auroc                       how well an uncertainty score separates wrong detections from correct ones
    spearman_rho                rank correlation, e.g. between corruption severity and mAP

Only NumPy is needed, so these run anywhere the detector runs.
Written with help from Claude (see the Acknowledgement of AI in the report).
"""
from __future__ import annotations

import numpy as np


def box_iou(a, b) -> float:
    """
    Intersection over union of two boxes given as (x1, y1, x2, y2): the top-left and
    bottom-right corners. It is the overlapping area divided by the area the two boxes
    cover between them.
    """
    ax1, ay1, ax2, ay2 = (float(v) for v in a)
    bx1, by1, bx2, by2 = (float(v) for v in b)

    overlap_w = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    overlap_h = max(0.0, min(ay2, by2) - max(ay1, by1))
    overlap = overlap_w * overlap_h

    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - overlap
    return overlap / union if union > 0 else 0.0


def match_detections(pred_boxes, pred_classes, pred_scores, gt_boxes, gt_classes,
                     iou_threshold: float = 0.5) -> np.ndarray:
    """
    Decide which detections are correct. A detection is correct if it has the same class
    as a labelled box and overlaps it with an IoU of at least iou_threshold.

    Detections are checked from most to least confident, and each labelled box can only
    be matched once, so a second box on the same weapon counts as wrong. This is the
    same rule mAP uses.

    Returns one True/False value per detection, in the order the detections were given.
    """
    pred_scores = np.asarray(pred_scores, dtype=float)
    correct = np.zeros(len(pred_boxes), dtype=bool)
    used = np.zeros(len(gt_boxes), dtype=bool)

    for i in np.argsort(-pred_scores, kind="stable"):
        best_iou, best_j = -1.0, -1
        for j in range(len(gt_boxes)):
            if used[j] or gt_classes[j] != pred_classes[i]:
                continue
            iou = box_iou(pred_boxes[i], gt_boxes[j])
            if iou > best_iou:
                best_iou, best_j = iou, j

        if best_j >= 0 and best_iou >= iou_threshold:
            correct[i] = True
            used[best_j] = True

    return correct


def expected_calibration_error(confidences, correct, n_bins: int = 10) -> float:
    """
    ECE, as in Equation 2.1 of the report. Detections are put into n_bins equally wide
    confidence bins; in each bin the gap between average confidence and accuracy is
    weighted by the share of detections in that bin, and the gaps are added up.
    0 means confidence matches accuracy exactly.
    """
    conf = np.asarray(confidences, dtype=float)
    corr = np.asarray(correct, dtype=float)
    if conf.size == 0:
        return 0.0
    if conf.min() < 0 or conf.max() > 1:
        raise ValueError("confidences must be between 0 and 1")

    # Bin b holds confidences in (b/n, (b+1)/n]; a confidence of exactly 0 goes in bin 0.
    bins = np.clip(np.ceil(conf * n_bins).astype(int) - 1, 0, n_bins - 1)

    ece = 0.0
    for b in range(n_bins):
        in_bin = bins == b
        if in_bin.any():
            ece += in_bin.mean() * abs(corr[in_bin].mean() - conf[in_bin].mean())
    return float(ece)


def _average_ranks(values) -> np.ndarray:
    """Rank values from 1 upwards; equal values share the average of their ranks."""
    values = np.asarray(values, dtype=float)
    order = np.argsort(values, kind="mergesort")
    sorted_values = values[order]
    ranks = np.empty(len(values))

    start = 0
    while start < len(values):
        end = start
        while end + 1 < len(values) and sorted_values[end + 1] == sorted_values[start]:
            end += 1
        ranks[order[start:end + 1]] = (start + end) / 2 + 1
        start = end + 1
    return ranks


def auroc(uncertainty, wrong) -> float:
    """
    The chance that a randomly picked wrong detection is more uncertain than a randomly
    picked correct one, with ties counting as half. 1 = uncertainty separates them
    perfectly, 0.5 = no better than guessing.
    """
    u = np.asarray(uncertainty, dtype=float)
    w = np.asarray(wrong, dtype=bool)
    n_wrong, n_correct = int(w.sum()), int((~w).sum())
    if n_wrong == 0 or n_correct == 0:
        raise ValueError("AUROC needs at least one wrong and one correct detection")

    # Mann-Whitney form: rank everything together and count how far the wrong ones sit above.
    ranks = _average_ranks(u)
    return float((ranks[w].sum() - n_wrong * (n_wrong + 1) / 2) / (n_wrong * n_correct))


def spearman_rho(x, y) -> float:
    """
    Spearman's rank correlation: Pearson's correlation of the ranks. -1 means that as
    x rises, y always falls; 0 means no consistent order.
    """
    rx = _average_ranks(x)
    ry = _average_ranks(y)
    if len(rx) != len(ry) or len(rx) < 2:
        raise ValueError("x and y need the same length, at least 2")

    rx -= rx.mean()
    ry -= ry.mean()
    denominator = np.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    if denominator == 0:
        raise ValueError("Spearman's rho is undefined when every value is the same")
    return float((rx * ry).sum() / denominator)
