"""Prefix constraints from the one-to-one COCO matching graph (ordinary GT)."""
from time import perf_counter

import numpy as np

from .gt_graph import cover_events, matching_events
from .certification import Order, IOU, envelope, fixed_actions, prefix_bounds, topk_members


def gt_witness_events(eligible, certain, possible, early, late):
    """Times at which a GT becomes reachable or a disjoint neighborhood is hit."""
    candidates, gt = np.nonzero(eligible & possible[:, None])
    first = np.full(eligible.shape[1], np.iinfo(np.int64).max, dtype=np.int64)
    np.minimum.at(first, gt, early[candidates])
    reachable = first[first < np.iinfo(np.int64).max]

    occupied_witnesses = np.zeros(eligible.shape[1], dtype=bool)
    certain_ids = np.flatnonzero(certain & eligible.any(axis=1))
    guaranteed = []
    for candidate in certain_ids[np.argsort(late[certain_ids], kind='stable')]:
        neighbors = eligible[candidate]
        if not np.any(occupied_witnesses & neighbors):
            guaranteed.append(late[candidate])
            occupied_witnesses |= neighbors
    return reachable, guaranteed


def certificate_paths(rank, low, high, source, overlaps, k=100, thresholds=IOU, *, local_orders=None, graph=False, attribution=False, pooled_order=None, prefix_trace=None):
    """Apply the same pre-edit rank inputs to A2, H02 (A3) and GT-constrained A5."""
    start = perf_counter()
    images, slots = rank.shape
    k = min(k, slots)
    n = images * k
    g = sum(row.shape[1] for row in overlaps)
    if g <= 0:
        raise ValueError('positive eligible GT count required')
    locals_ = local_orders
    if locals_ is None:
        locals_ = [Order.build(*row) for row in zip(rank, low, high, source, strict=True)]
    certain, possible = map(np.stack, zip(*(topk_members(o, k) for o in locals_), strict=True))
    pooled = pooled_order if pooled_order is not None else Order.build(rank, low, high, source)
    early, late = pooled.positions(certain.ravel(), possible.ravel())
    names = ('A2', 'A3', 'A5', 'A6') if graph else ('A2', 'A3', 'A5')
    if attribution:
        if not graph:
            raise ValueError('graph attribution requires both graph bounds')
        names += ('matching', 'occupancy')
    results = {method: [] for method in names}
    common_time = perf_counter() - start
    elapsed = dict.fromkeys(results, 0.0)

    def summarize(pair, method):
        results[method].append([100 * envelope(edge, g).mean() for edge in pair])

    def events_at(events):
        return np.bincount(np.minimum(events, n+1), minlength=n+2).cumsum()[1:n+1]

    c, p = certain.ravel(), possible.ravel()
    empty = np.zeros(n if n == c.size else c.size, dtype=bool)
    for threshold in thresholds:
        start = perf_counter()
        geometric_fp = np.concatenate([~(ov >= threshold).any(axis=1) for ov in overlaps])
        summarize(prefix_bounds(early, late, empty, c & geometric_fp,
                                p & ~geometric_fp, p, n, g), 'A2')
        elapsed['A2'] += perf_counter() - start

        start = perf_counter()
        actions = np.concatenate([fixed_actions(ov, o, ci, pi, threshold)
                                  for ov, o, ci, pi in zip(overlaps, locals_, certain, possible, strict=True)])
        tp, fp = actions >= 0, actions == -1
        before = prefix_bounds(early, late, c & tp, c & fp, p & ~fp, p & ~tp, n, g)
        summarize(before, 'A3')
        elapsed['A3'] += perf_counter() - start

        start = perf_counter()
        upper_events, lower_events = [], []
        for ov, ci, pi, li, hi in zip(overlaps, certain, possible,
                                      early.reshape(rank.shape), late.reshape(rank.shape), strict=True):
            reachable, hit = gt_witness_events(ov >= threshold, ci, pi, li, hi)
            upper_events.extend(reachable)
            lower_events.extend(hit)
        lower = np.maximum(before[0], events_at(np.asarray(lower_events, dtype=np.int64)))
        upper = np.minimum(before[1], events_at(np.asarray(upper_events, dtype=np.int64)))
        if np.any(lower > upper):
            raise ArithmeticError('inconsistent pre-edit prefix constraints')
        summarize((lower, upper), 'A5')
        elapsed['A5'] += perf_counter() - start

        if graph:
            start = perf_counter()
            match_events, hit_events = [], []
            for ov, ci, pi, li, hi in zip(overlaps, certain, possible,
                                          early.reshape(rank.shape), late.reshape(rank.shape), strict=True):
                e = ov >= threshold
                match_events.extend(matching_events(e, pi, li))
                hit_events.extend(cover_events(e, ci, hi))
            lo_graph = np.maximum(lower, events_at(np.asarray(hit_events, dtype=np.int64)))
            hi_graph = np.minimum(upper, events_at(np.asarray(match_events, dtype=np.int64)))
            if np.any(lo_graph > hi_graph):
                raise ArithmeticError('inconsistent graph prefix constraints')
            summarize((lo_graph, hi_graph), 'A6')
            elapsed['A6'] += perf_counter() - start
            if prefix_trace is not None:
                def changes(prefix):
                    events = np.r_[0, np.flatnonzero(np.diff(prefix)) + 1]
                    return np.stack((events + 1, prefix[events]), axis=1).tolist()

                prefix_trace.append(dict(iou=float(threshold), positions=n, gt=g,
                                         lower=changes(lo_graph), upper=changes(hi_graph)))
            if attribution:
                summarize((lower, hi_graph), 'matching')
                summarize((lo_graph, upper), 'occupancy')

    elapsed['A5'] += elapsed['A3']
    if graph:
        elapsed['A6'] += elapsed['A5']
    return {method: tuple(np.mean(values, axis=0)) for method, values in results.items()}, {
        method: common_time + seconds for method, seconds in elapsed.items() if method not in ('matching', 'occupancy')}
