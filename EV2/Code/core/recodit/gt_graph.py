"""Matching upper events and small-component occupancy-cover lower events."""
import numpy as np


def matching_events(eligible, possible, early):
    """Each returned event adds one to the maximum matching of the possible prefix."""
    use = np.flatnonzero(possible & eligible.any(axis=1))
    by_node = [np.flatnonzero(edges) for edges in eligible]
    owner = np.full(eligible.shape[1], -1, dtype=int)

    def try_augment(node, seen):
        for gt in by_node[node]:
            if seen[gt]:
                continue
            seen[gt] = True
            if owner[gt] < 0 or try_augment(owner[gt], seen):
                owner[gt] = node
                return True
        return False

    result = []
    for candidate in use[np.argsort(early[use], kind='stable')]:
        if try_augment(candidate, np.zeros(len(owner), dtype=bool)):
            result.append(early[candidate])
    return result


def cover_events(eligible, certain, late, cap=8):
    """Minimum GT hitting-set cardinalities by forced prefix, componentwise.

    Large components contribute a disjoint-witness lower envelope instead.
    """
    ids = np.flatnonzero(certain & eligible.any(axis=1))
    if not ids.size:
        return []

    simple = {int(i):np.flatnonzero(eligible[i]) for i in ids}
    parent = list(range(eligible.shape[1]))

    def root(v):
        while parent[v] != v:
            parent[v] = parent[parent[v]]
            v = parent[v]
        return v

    for row in simple.values():
        for v in row[1:]:
            parent[root(int(v))] = root(int(row[0]))

    components = {}
    for i in ids[np.argsort(late[ids], kind='stable')]:
        row = simple[int(i)]
        components.setdefault(root(int(row[0])), []).append((int(late[i]),row))
    increments = []
    for entries in components.values():
        universe = sorted({int(g) for _, row in entries for g in row})
        if len(universe) > cap:
            seen = set()
            for k,row in entries:
                view = set(map(int,row))
                if seen.isdisjoint(view):
                    increments.append(k)
                    seen.update(view)
            continue
        index = {gt:j for j,gt in enumerate(universe)}
        subsets = np.arange(1 << len(index), dtype=np.int64)
        count = np.array([int(x).bit_count() for x in subsets])
        valid = np.ones(len(count),dtype=bool)
        prev = 0
        for k,row in entries:
            mask = sum(1 << index[int(gt)] for gt in row)
            valid &= (subsets & mask) != 0
            required = int(count[valid].min())
            increments.extend([k] * (required-prev))
            prev = required
    return increments
