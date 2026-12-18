"""Port historical graph constraints to exact AP endpoints and isolate their increments."""
from time import perf_counter, process_time

import numpy as np

from quota import quota_positions
from recodit.certification import IOU, Order, fixed_actions, prefix_bounds, topk_members
from recodit.exact_ap import ap_points, events
from recodit.gt_graph import cover_events, matching_events
from recodit.gt_prefix import gt_witness_events
from recodit.pooled_pairs import RelevantPooledOrder
from recodit.shared_batches import SharedBatchOrder, budget_max

CHAIN = ("A0", "A1", "A2", "A3", "A4", "A5", "A6-M", "A6-O", "A6-Full")
SHARED = CHAIN[3:]
POOLED = CHAIN[4:]
GT_STAGE = CHAIN[5:]


def exact_members(order, rank, shifts, budget, k):
    # For one local row the same two-origin initial-segment argument used
    # by pooled positions applies to all eligible Top-K competitors.
    all_candidates = np.ones(len(rank), dtype=bool)
    bounds = RelevantPooledOrder(order, rank, shifts, budget, all_candidates)
    earliest, latest = bounds.positions(all_candidates, all_candidates)
    return latest <= k, earliest <= k


def stages(arm, overlaps, free, budget, included=(), mode="A6-Full", *, trace=None, oracle=None, cap=100, joint=None, capture=None):
    start, cpu = perf_counter(), process_time()
    from recodit.contract import arm_check
    if mode not in CHAIN+('A6-LocalTopK','A6-Quota'):raise ValueError('unknown method')
    arm_check(arm,overlaps,free,budget,included,cap)
    anchor, deltas, origin = (arm[0].astype(np.int64,copy=False),arm[1].astype(np.int64,copy=False),arm[2])
    rank = anchor + deltas[list(included)].sum(axis=0) if included else anchor
    shifts = np.moveaxis(deltas[list(free)], 0, -1)
    shifts = shifts.reshape(rank.size, len(free))
    budget = min(budget - len(included), len(free))
    high = rank + budget_max(shifts, budget).reshape(rank.shape)
    k = min(cap, rank.shape[1])
    n = k * len(rank)
    g = sum(ov.shape[1] for ov in overlaps)
    marginal = [Order.build(row, row, ceiling, src)
                for row, ceiling, src in zip(rank, high, origin, strict=True)]
    ranks_by_row = shifts.reshape(*rank.shape, len(free))
    if mode in SHARED:
        orders = [SharedBatchOrder(o, r, h, budget)
                  for o, r, h in zip(marginal, rank, ranks_by_row, strict=True)]
    else:
        orders = marginal
    members = [topk_members(o, k) for o in marginal]
    if mode in ("A6-LocalTopK", "A6-Quota"):
        orders = [SharedBatchOrder(o, r, h, budget)
                  for o, r, h in zip(marginal, rank, ranks_by_row, strict=True)]
        members = [exact_members(o, r, s, budget, k)
                   for o, r, s in zip(marginal, rank, ranks_by_row, strict=True)]
    c, p = map(np.stack, zip(*members, strict=True))
    if oracle is not None:
        c, p = oracle["certain"], oracle["possible"]
    marginal_pool = Order.build(rank, rank, high, origin)
    pooled = marginal_pool
    if mode in POOLED or mode in ("A6-LocalTopK", "A6-Quota"):
        relevant = np.concatenate([(ov >= IOU[0]).any(axis=1) for ov in overlaps])
        pooled = RelevantPooledOrder(pooled, rank.ravel(), shifts, budget, relevant)
    early, late = pooled.positions(c.ravel(), p.ravel())
    if mode == "A6-Quota":
        ids, lo_quota, hi_quota = quota_positions(marginal_pool, p.ravel(), k, relevant, rank.shape)
        early[ids] = np.maximum(early[ids], lo_quota)
        late[ids] = np.minimum(late[ids], hi_quota)
        if np.any(early[ids] > late[ids]):
            raise ArithmeticError("inconsistent eligible positions")
    if oracle is not None and "early" in oracle:
        early[p.ravel()] = oracle["early"][p.ravel()]
        late[p.ravel()] = oracle["late"][p.ravel()]
    if capture is not None:
        assert mode=='A6-LocalTopK' and joint is None and oracle is None
        capture.append((rank,shifts,origin,budget,overlaps,c,p,early,late,n))
    if joint is not None:
        if mode!='A6-LocalTopK' or oracle is not None:raise ValueError('local parent required')
        from joint_prefix import strengthen
        separate,combined=strengthen(rank,shifts,origin,budget,overlaps,c,p,early,late,n,joint)
    setup_wall, setup_cpu = perf_counter() - start, process_time() - cpu
    cflat, pflat = c.ravel(), p.ravel()

    def cumulative(points):
        counts = np.bincount(np.minimum(np.asarray(points, dtype=np.int64), n + 1),
                             minlength=n + 2)
        return counts.cumsum()[1:n + 1]

    lows, highs = [], []
    for threshold_index, threshold in enumerate(IOU):
        if mode == "A1":
            fp = np.concatenate([~(row >= threshold).any(axis=1) for row in overlaps])
            tp = np.zeros_like(fp)
        else:
            actions = np.concatenate([fixed_actions(ov, o, a, z, threshold)
                                      for ov, o, a, z in zip(overlaps, orders, c, p, strict=True)])
            tp, fp = actions >= 0, actions == -1
        possible_tp, possible_fp = pflat & ~fp, pflat & ~tp
        if oracle is not None and "can_tp" in oracle:
            possible_tp, possible_fp = oracle["can_tp"][threshold_index], oracle["can_fp"][threshold_index]
            tp, fp = pflat & ~possible_fp, pflat & ~possible_tp
        low, high = prefix_bounds(early, late, cflat & tp, cflat & fp,
                                  possible_tp, possible_fp, n, g)
        if mode in GT_STAGE or mode in ("A6-LocalTopK", "A6-Quota"):
            reach, witness, match, cover = [], [], [], []
            for ov, a, z, e, l in zip(overlaps, c, p, early.reshape(rank.shape),
                                      late.reshape(rank.shape), strict=True):
                eligible = ov >= threshold
                reachable, occupied = gt_witness_events(eligible, a, z, e, l)
                reach.extend(reachable)
                witness.extend(occupied)
                if mode in ("A6-M", "A6-Full", "A6-LocalTopK", "A6-Quota"):
                    match.extend(matching_events(eligible, z, e))
                if mode in ("A6-O", "A6-Full", "A6-LocalTopK", "A6-Quota"):
                    cover.extend(cover_events(eligible, a, l))
            low = np.maximum(low, cumulative(witness))
            high = np.minimum(high, cumulative(reach))
            if match:
                high = np.minimum(high, cumulative(match))
            if cover:
                low = np.maximum(low, cumulative(cover))
        if joint is not None:
            joint.setdefault('base',[]).append((low,high))
            joint.setdefault('separate',[]).append((np.maximum(low,separate[0][threshold_index]),np.minimum(high,separate[1][threshold_index])))
            low=np.maximum(low,combined[0][threshold_index])
            high=np.minimum(high,combined[1][threshold_index])
        if np.any(low > high):
            raise ArithmeticError("inconsistent integer TP prefix bounds")
        if trace is not None:
            trace.append((low, high))
        lows.append((*events(low, g), g))
        highs.append((*events(high, g), g))
    return (ap_points(lows), ap_points(highs)), {
        "method_setup_wall": setup_wall, "method_setup_cpu": setup_cpu,
        "core_wall": perf_counter() - start - setup_wall, "core_cpu": process_time() - cpu - setup_cpu,
        "certain": int(cflat.sum()), "possible": int(pflat.sum()),
    }

