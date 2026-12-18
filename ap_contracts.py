"""AP for ordinary fixed-GT TP prefixes, with explicit sampling contracts."""

from fractions import Fraction

import numpy as np
from recodit.exact_ap import validate_events

COCO_RECALL = np.linspace(0.0, 1.0, 101)
COCO_EPSILON = np.spacing(1)


def cocoeval_from_events(positions, counts, gt):
    """Sample monotone TP events with COCOeval's precision arithmetic."""
    positions = np.asarray(positions)
    counts = np.asarray(counts)
    if gt == 0:
        return np.full(101, np.nan)
    validate_events(positions,counts,gt)
    if not counts.size:
        return np.zeros(101)
    precision = counts / (positions + COCO_EPSILON)
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    indexes = np.searchsorted(counts / gt, COCO_RECALL, side="left")
    return np.append(precision, 0.0)[indexes]


def rational_from_events(positions, counts, gt):
    """Evaluate the rational grid and precisions using exact arithmetic."""
    if gt == 0:
        return None
    validate_events(np.asarray(positions),np.asarray(counts),gt)
    return sum(
        (
            max(
                (Fraction(int(tp), int(k)) for k, tp in zip(positions, counts, strict=True)
                 if 100 * int(tp) >= r * gt),
                default=Fraction(0),
            )
            for r in range(101)
        ),
        start=Fraction(0),
    ) / 101


def grid_disagreements(gt):
    """Compare the first integer TP count reaching each of the 101 samples."""
    if gt <= 0:
        raise ValueError("positive GT count required")
    ranks = np.arange(101, dtype=np.int64)
    rational = (ranks * gt + 99) // 100
    coco = np.searchsorted(np.arange(gt + 1) / gt, COCO_RECALL)
    return [(int(r), int(rational[r]), int(coco[r]))
            for r in np.flatnonzero(rational != coco)]

