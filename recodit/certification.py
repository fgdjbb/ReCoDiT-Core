"""Deterministic certificates for fixed-population, common-denominator reference edits."""
from dataclasses import dataclass
import numpy as np

IOU = np.linspace(.5, .95, 10)
RECALL = np.linspace(0., 1., 101)
UNKNOWN = -2
UNMATCHED = -1


@dataclass
class Order:
    """One row or flattened roster. Lower keys sort first, origins are 0/1."""
    original: np.ndarray
    low: np.ndarray
    high: np.ndarray
    origin: np.ndarray

    @classmethod
    def build(cls, rank, low, high, origin):
        n = rank.size
        from .contract import check,extent
        for v in (rank,low,high):
            check(v.size==n and v.dtype.kind in 'iu' and n,'order encoding')
            extent(n,max(abs(int(v.min())),abs(int(v.max()))))
        keys = np.arange(n)
        return cls(*(np.asarray(a).ravel().astype(np.int64) * n + keys
                     for a in (rank, low, high)), origin.ravel().astype(bool))

    def precedes(self, a, b):
        return np.where(self.origin[a] == self.origin[b],
                        self.original[a] < self.original[b], self.high[a] < self.low[b])

    def positions(self, certain, possible):
        """Guaranteed one-based position range conditional on an item being present."""
        low = np.ones(len(self.original), dtype=np.int64)
        high = low.copy()
        for origin in (False, True):
            own = self.origin == origin
            other = ~own
            low[own] += np.searchsorted(np.sort(self.original[own & certain]), self.original[own])
            low[own] += np.searchsorted(np.sort(self.high[other & certain]), self.low[own])
            high[own] += np.searchsorted(np.sort(self.original[own & possible]), self.original[own])
            high[own] += np.searchsorted(np.sort(self.low[other & possible]), self.high[own])
        return low, high

    def differential_pairs(self, tp, fp):
        """All baseline TP–FP pairs, and the subset proved to stay in baseline order."""
        same = 0
        cross = 0
        for origin in (False, True):
            t = tp & (self.origin == origin)
            f = fp & (self.origin == origin)
            same += int(t.sum()) * int(f.sum())
            for left, right in ((t, fp & (self.origin != origin)),
                                (f, tp & (self.origin != origin))):
                # Intervals contain original scores only if no common shift. In general
                # count the intersection of baseline-directed and interval-directed pairs.
                cross += dominance_count(self.original[left], self.high[left],
                                         self.original[right], self.low[right])
        return int(tp.sum()) * int(fp.sum()), same + cross


def dominance_count(a, b, c, d):
    """Count a_i<c_j AND b_i<d_j. In these edits each origin is monotone in both keys."""
    left = np.argsort(a)
    if len(left) == 0 or len(c) == 0:
        return 0
    xs, ys = a[left], b[left]
    if not np.all(ys[:-1] <= ys[1:]):
        # General safe path for valid user-provided intervals, not needed by G2.
        return sum(np.count_nonzero((a < x) & (b < y)) for x, y in zip(c, d, strict=True))
    return int(np.minimum(np.searchsorted(xs, c), np.searchsorted(ys, d)).sum())


def topk_members(order, k):
    all_ = np.ones(len(order.original), dtype=bool)
    earliest, latest = order.positions(all_, all_)
    return latest <= k, earliest <= k


def fixed_actions(overlap, order, certain, possible, threshold):
    """Noncrowd, nonignored G2 matching. Return guaranteed GT IDs, FP, or unknown.

    Earlier competitors influence a proof only through their already certified action.
    An optional earlier candidate with unknown action is conservatively unresolved.
    """
    eligible = overlap >= threshold
    acts = np.full(len(eligible), UNKNOWN, dtype=np.int32)
    acts[~np.any(eligible, axis=1)] = UNMATCHED
    already = np.flatnonzero(possible & (acts == UNKNOWN))
    already = already[np.argsort(order.original[already])]
    if not already.size:
        return acts
    e = eligible[already]
    conflict = (e.astype(np.int32) @ e.T.astype(np.int32)) > 0
    for i, a in enumerate(already):
        if not certain[a]:
            continue
        peers = already[np.flatnonzero(conflict[i] & (already != a))]
        earlier = peers[~order.precedes(a, peers)]
        if not np.all(order.precedes(earlier, a) & (acts[earlier] != UNKNOWN)):
            continue
        avail = eligible[a].copy()
        used = acts[earlier]
        avail[used[used >= 0]] = False
        valid = np.flatnonzero(avail)[::-1]
        acts[a] = valid[np.argmax(overlap[a, valid])] if len(valid) else UNMATCHED
    return acts


def envelope(tp, g):
    """COCO interpolation for a monotone prefix TP vector, densely over effective prefixes."""
    if g <= 0:
        return np.full(101, np.nan)
    tp = np.asarray(tp)
    if not len(tp):
        return np.zeros(101)
    precision = np.maximum.accumulate((tp / np.arange(1, len(tp) + 1))[::-1])[::-1]
    ix = np.searchsorted(tp / g, RECALL)
    return np.where(ix < len(tp), precision[np.minimum(ix, len(tp) - 1)], 0.)


def prefix_bounds(lo, hi, certain_tp, certain_fp, possible_tp, possible_fp, n, g):
    """Bounds for arbitrary optional identities at fixed effective detection count n."""
    def cumulative(val, mask):
        return np.bincount(np.minimum(val[mask], n + 1), minlength=n + 2).cumsum()[1:n+1]

    k = np.arange(1, n + 1)
    lower = np.maximum(cumulative(hi, certain_tp), k - cumulative(lo, possible_fp))
    upper = np.minimum.reduce([cumulative(lo, possible_tp), k - cumulative(hi, certain_fp),
                               np.full(n, g)])
    # True prefix T is nondecreasing. The reverse suffix minimum and forward maximum
    # preserve safety even if capacity-based raw bounds are not monotone.
    lower = np.maximum.accumulate(lower)
    upper = np.minimum.accumulate(upper[::-1])[::-1]
    if np.any(lower > upper):
        raise ValueError('infeasible declared rank/label bounds')
    return lower, upper


def interval_difference(a, b):
    return (a[0] - b[1], a[1] - b[0])


def sign(bounds):
    return 1 if bounds[0] > 1e-10 else -1 if bounds[1] < -1e-10 else 0


def certify(rank, lo, hi, source, overlap, k=100):
    """Offline G2 single-category certificate with ordinary fixed ground truth."""
    g = sum(x.shape[1] for x in overlap)
    if not g:
        raise ValueError('AP not estimable without eligible GT')
    m, q = rank.shape
    k = min(k, q)
    locals_ = [Order.build(*row) for row in zip(rank, lo, hi, source, strict=True)]
    member = [topk_members(o, k) for o in locals_]
    certain, possible = (np.stack(col).ravel() for col in zip(*member, strict=True))
    fixed = certain.reshape(m, q).sum(axis=1) == k
    global_ = Order.build(rank, lo, hi, source)
    low, high = global_.positions(certain, possible)
    lows, highs, matched, counts, threshold_rows = [], [], [], [], []
    for threshold in IOU:
        actions = np.concatenate([fixed_actions(ov, o, c, p, threshold)
                                  for ov, o, (c, p) in zip(overlap, locals_, member, strict=True)])
        known = actions != UNKNOWN
        tp, fp = actions >= 0, actions == UNMATCHED
        match = fixed & (certain & ~known).reshape(m, q).sum(axis=1).__eq__(0)
        matched.append(match)
        pairs, kept = global_.differential_pairs(certain & tp, certain & fp)
        counts.append((pairs, kept))
        a, b = prefix_bounds(low, high, certain & tp, certain & fp,
                             possible & ~fp, possible & ~tp, m*k, g)
        lows.append(envelope(a, g).mean()*100)
        highs.append(envelope(b, g).mean()*100)
        threshold_rows.append(dict(iou=threshold, pairs=pairs, certified_pairs=kept,
                                   fixed_match_images=int(match.sum()),
                                   lower=lows[-1], upper=highs[-1]))
    strict = bool(np.all(matched))
    exact = strict and all(p == c for p, c in counts)
    return dict(images=m, gt=g, topk_images=int(fixed.sum()),
                matching_images=int(np.all(matched, axis=0).sum()),
                certain_candidates=int(certain.sum()), possible_candidates=int(possible.sum()),
                diff_pairs=sum(p for p, _ in counts), certified_diff_pairs=sum(c for _, c in counts),
                exact=exact, strict_available=strict, lower=float(np.mean(lows)), upper=float(np.mean(highs)),
                thresholds=threshold_rows)

