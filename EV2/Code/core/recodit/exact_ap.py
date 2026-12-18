"""Strict AP endpoints for ordinary, fixed-length, nonignored prefixes."""
from fractions import Fraction

import numpy as np

RECALL = np.linspace(0.0, 1.0, 101)
MAX_SAFE_INTEGER = 2**53 - 1
# 1010 summands plus final normalization and AP-point scaling. For nonnegative
# normal binary64 arithmetic every element traverses at most 1012 operations.
COCO_REDUCTION_GUARD_POINTS = Fraction(100 * 1012, 2**53 - 1012)


def require_ordinary(positive_gt, *, ignore=False, crowd=False):
    if positive_gt <= 0 or ignore or crowd:
        raise ValueError("certificate requires positive GT and ordinary, nonignored matching")


def events(prefix, gt):
    """Compress an integer, nondecreasing prefix envelope by its jumps."""
    require_ordinary(gt)
    prefix = np.asarray(prefix)
    if not np.issubdtype(prefix.dtype, np.integer) or prefix.ndim != 1:
        raise ValueError("expected a vector of integer counts")
    pos = np.r_[1, np.flatnonzero(np.diff(prefix) != 0) + 2] if prefix.size else np.zeros(0, int)
    counts = prefix[pos - 1]
    validate_events(pos, counts, gt, n=prefix.size)
    return pos, counts


def validate_events(pos, counts, gt, n=None):
    """Check canonical changes. Supply trusted n to check the pool and its end.

    With no length, check the representation on its shortest possible pool.
    A constant tail affects neither sampled AP grid. Never infer a ledger length.
    """
    if isinstance(gt, bool) or not isinstance(gt, (int, np.integer)):
        raise ValueError("integer GT count required")
    require_ordinary(gt)
    if n is not None and (isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 0):
        raise ValueError("invalid pool length")
    if any(not isinstance(x, np.ndarray) or x.ndim != 1 or x.dtype.kind not in "iu"
           for x in (pos, counts)) or pos.shape != counts.shape:
        raise ValueError("positions and counts must match as integer vectors")
    if n is not None and (bool(n) != bool(pos.size) or (pos.size and int(pos[-1]) > int(n))):
        raise ValueError("events inconsistent with pool length")
    if ((pos.size and pos[0] != 1) or np.any(counts < 0)
            or np.any(counts > int(gt)) or np.any(pos[1:] <= pos[:-1])
            or np.any(counts[1:] <= counts[:-1])
            or np.any(counts.astype(np.uint64, copy=False) > pos.astype(np.uint64, copy=False))):
        raise ValueError("invalid canonical prefix events")


def rational_grid(pos, counts, gt):
    """Exact suffix maxima at the first event attaining each recall sample."""
    pos, counts = np.asarray(pos), np.asarray(counts)
    validate_events(pos, counts, gt)
    suffix = [Fraction(0)] * (len(pos) + 1)
    best_n, best_d = 0, 1
    for index in range(len(pos) - 1, -1, -1):
        n, d = int(counts[index]), int(pos[index])
        if n * best_d > best_n * d:
            best_n, best_d = n, d
            suffix[index] = Fraction(n, d)
        else:
            suffix[index] = suffix[index + 1]
    cursor = 0
    result = []
    for r in range(101):
        while cursor < len(counts) and 100 * int(counts[cursor]) < r * int(gt):
            cursor += 1
        result.append(suffix[cursor])
    return result


def coco_grid(pos, counts, gt):
    """Float64 precision vector of the official ordinary-GT accumulation map."""
    pos, counts = np.asarray(pos), np.asarray(counts)
    validate_events(pos, counts, gt)
    if gt > MAX_SAFE_INTEGER or (len(pos) and int(pos[-1]) > MAX_SAFE_INTEGER):
        raise ValueError("integer cumulative sums must be exactly representable in binary64")
    precision = counts.astype(np.float64) / (pos.astype(np.float64) + np.spacing(1))
    suffix = np.maximum.accumulate(precision[::-1])[::-1]
    take = np.searchsorted(counts.astype(np.float64) / np.float64(gt), RECALL, side="left")
    return np.r_[suffix, 0.0][take]


def ap_points(levels, contract="R"):
    """Endpoint in exact AP points, prior to COCO's final reduction error."""
    if contract not in ("R", "C") or len(levels) != 10:
        raise ValueError("expected R or C and ten IoU thresholds for one valid class")
    grid = rational_grid if contract == "R" else coco_grid
    if contract == "R":
        total = sum(sum(grid(p, t, g), Fraction(0)) for p, t, g in levels)
    else:
        total = sum(
            Fraction.from_float(float(value))
            for p, t, g in levels for value in grid(p, t, g)
        )
    return total * Fraction(100, 1010)


def outward_c(lower, upper):
    """Cover a 1010-element ordinary COCO reduction and scale to AP points."""
    return max(Fraction(0), lower - COCO_REDUCTION_GUARD_POINTS), min(
        Fraction(100), upper + COCO_REDUCTION_GUARD_POINTS
    )


def difference(left, right):
    return left[0] - right[1], left[1] - right[0]


def add(left, right):
    return left[0] + right[0], left[1] + right[1]


def margin_status(bounds, margin):
    """Inclusive one-sided margin decision. Return zero for abstention."""
    target = Fraction(str(margin))
    if target < 0 or bounds[0] > bounds[1]:
        raise ValueError("invalid margin or interval")
    if bounds[0] > 0 and bounds[0] >= target:
        return 1
    if bounds[1] < 0 and bounds[1] <= -target:
        return -1
    return 0

