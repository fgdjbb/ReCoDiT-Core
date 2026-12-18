"""Fixed per-image selection count and shared local membership."""
import numpy as np


def quota_positions(order, selected_possible, k, relevant, shape):
    """Use all raw predecessors per image, capped by its top-K quota.

    Every true predecessor set is ordered before the query in that image.
    Its first min(K, count) identities are the ones selected into the pool.
    """
    n = order.original.size
    ids = np.flatnonzero(selected_possible & relevant)
    floor = np.ones(len(ids), dtype=np.int64)
    ceiling = np.ones(len(ids), dtype=np.int64)
    local = np.arange(n).reshape(shape)
    for image in local:
        regardless = np.zeros(len(ids), dtype=np.int64)
        maybe = np.zeros(len(ids), dtype=np.int64)
        for source in (False, True):
            these = image[order.origin[image] == source]
            same = order.origin[ids] == source
            same_keys = order.original[ids[same]]
            same_count = np.searchsorted(np.sort(order.original[these]), same_keys)
            regardless[same] += same_count
            maybe[same] += same_count
            opposite = ids[~same]
            regardless[~same] += np.searchsorted(np.sort(order.high[these]), order.low[opposite])
            maybe[~same] += np.searchsorted(np.sort(order.low[these]), order.high[opposite])
        floor += np.minimum(k, regardless)
        ceiling += np.minimum(k, maybe)
    return ids, floor, ceiling

