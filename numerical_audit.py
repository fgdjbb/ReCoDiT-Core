"""Reproduce boundaries, check official COCOeval, and audit frozen ledgers."""

import argparse
import csv
from contextlib import redirect_stdout
from hashlib import sha256
from importlib.metadata import version
from io import StringIO
from itertools import product
import json
from math import comb
from pathlib import Path

import numpy as np

from recodit.exact_ap import events
from ap_contracts import cocoeval_from_events, grid_disagreements, rational_from_events
from recodit.certification import envelope
from recodit.compact_replay import CompactReplay
from recodit.shared_batches import ap_from_labels

TOL = 1e-10


def write_rows(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def official(labels, gt, *, cap=100, iou=None, ties=False, crowd=False, empty_cat=False):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    """Use real bbox matching and accumulation with deterministic image/slot IDs."""
    ids = list(range(1, 1 + gt))
    ground_truth = [
        dict(id=i, image_id=1, category_id=1, bbox=[10 * i, 0, 2, 2],
             area=4, iscrowd=int(crowd and i == gt))
        for i in ids
    ]
    used = 0
    detection = []
    for k, label in enumerate(labels):
        if label:
            used += 1
        x = 10 * used if label else -10 * (k + 1)
        detection.append(dict(
            id=k + 1, image_id=1, category_id=1, bbox=[x, 0, 1 if iou == .5 else 2, 2],
            area=2 if iou == .5 else 4, score=1.0 if ties else -float(k), iscrowd=0,
        ))
    with redirect_stdout(StringIO()):
        coco, dets = COCO(), COCO()
        base = dict(images=[dict(id=1)], categories=[dict(id=1), dict(id=2)] if empty_cat
                    else [dict(id=1)], info={})
        coco.dataset = dict(base, annotations=ground_truth)
        dets.dataset = dict(base, annotations=detection)
        coco.createIndex()
        dets.createIndex()
        engine = COCOeval(coco, dets, "bbox")
        engine.params.maxDets = [cap]
        engine.params.areaRng = [[0, 1e10]]
        if iou is not None:
            engine.params.iouThrs = np.array([iou, .75])
        engine.evaluate()
        engine.accumulate()
    return engine.eval["precision"][:, :, :, 0, 0]


def evaluate_fixture(name, labels, gt, **settings):
    observed = official(labels, gt, **settings)
    selected = np.array(labels[:settings.get("cap", 100)], dtype=np.int8)
    g = gt
    if settings.get("crowd"):
        selected = selected[~((selected == 1) & (np.cumsum(selected) == gt))]
        g -= 1
    counts = selected.cumsum()
    positions = np.arange(1, 1 + len(selected))
    args = (*events(counts,g),g) if g else (positions,counts,g)
    expected = cocoeval_from_events(*args)
    if g:
        np.testing.assert_allclose(observed[0, :, 0], expected, atol=1e-15, rtol=0)
    else:
        assert np.all(observed == -1)
    if settings.get("iou") == .5:
        assert np.all(observed[1, :, 0] == 0)
    if settings.get("empty_cat"):
        assert np.all(observed[:, :, 1] == -1)
    rational = rational_from_events(*args)
    production = envelope(counts, g)
    np.testing.assert_allclose(production, expected, atol=1e-15, rtol=0, equal_nan=True)
    if g:
        np.testing.assert_allclose(ap_from_labels([selected], g), 100 * expected.mean(),
                                   atol=TOL, rtol=0)
    return dict(case=name, gt=g, candidates=len(selected),
                rational_ap=float(rational * 100) if rational is not None else "",
                coco_ap=100 * float(observed[0, :, 0].mean()) if g else "",
                production_ap=100 * float(production.mean()) if g else "",
                status="PASS")


def verify_bounded_cases():
    rng = np.random.default_rng(9000)
    exhaustive = [
        (np.array(labels), gt)
        for n in range(1, 8) for labels in product((0, 1), repeat=n)
        for gt in (1, 6, 10, 20, 100) if sum(labels) <= gt
    ]
    stochastic = [(rng.integers(0, 2, size=int(rng.integers(6, 41))), gt)
                  for gt in rng.integers(40, 200, size=128)]
    for labels, gt in exhaustive + stochastic:
        prefix = labels.cumsum()
        positions = np.arange(1, 1 + len(labels))
        low = np.maximum(prefix - 1, 0)
        high = np.minimum.reduce([prefix + 1, positions, np.full_like(prefix, gt)])
        for lower, exact, upper in (
            tuple(rational_from_events(*events(x,gt),gt) for x in (low, prefix, high)),
            tuple(cocoeval_from_events(*events(x,gt),gt).mean() for x in (low, prefix, high)),
        ):
            assert lower <= exact <= upper
        np.testing.assert_allclose(envelope(prefix, gt), cocoeval_from_events(*events(prefix,gt),gt),
                                   atol=1e-15, rtol=0)
    for labels, gt in stochastic[:32]:
        evaluate_fixture("random_official", labels.tolist(), int(gt))
    overlap = [np.array([[0.], [1.], [0.], [0.]])]
    rank = np.array([[0, 0, 2, 3]])
    shifts = np.array([[[0, 0, 0, 1]], [[1, 0, 1, 1]]])
    engine = CompactReplay(rank, shifts, np.array([[False, True, False, True]]),
                           overlap, None, cap=1)
    for choice, labels in [((), [0]), ((0,), [0]), ((1,), [1]), ((0, 1), [1])]:
        assert abs(engine.evaluate(choice) - float(official(labels, 1, cap=1)[0].mean()) * 100) < TOL
    return len(exhaustive), len(stochastic)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    options = parser.parse_args()
    cases = [
        ("100GT_35TP", [1]*35, 100, {}),
        ("all_tp_grid_equalities", [1]*100, 100, {}),
        ("nondivisor_gt", [1]*24, 53, {}),
        ("alternation", [1,0]*15, 53, {}),
        ("no_tp", [0]*5, 2, {}),
        ("empty_gt", [0,0], 0, {}),
        ("no_candidates", [], 3, {}),
        ("small_cap", [1,0,1,1,1], 5, {"cap": 2}),
        ("iou_threshold_equality", [1,0], 2, {"iou": .5}),
        ("stable_original_slot_ties", [0,1,1], 3, {"ties": True}),
        ("category_and_crowd", [1,1,0], 2, {"crowd": True, "empty_cat": True}),
        ("half_point_boundary", [0]*199 + [1], 1, {"cap": 200}),
        ("one_point_boundary", [0]*99 + [1], 1, {}),
    ]
    rows = [evaluate_fixture(name, labels, gt, **kwargs) for name, labels, gt, kwargs in cases]
    count, random = verify_bounded_cases()
    write_rows(options.output / "NUMERICAL_EDGE_CASES.csv", rows)
    official_source = Path(__import__("pycocotools.cocoeval", fromlist=[""]).__file__)
    print(json.dumps(dict(
        official_version=version("pycocotools"),
        official_source_sha256=sha256(official_source.read_bytes()).hexdigest(),
        exhaustive=count, random_prefix=random, random_official=32,
        synthetic_boundary=rows[0],
    ), indent=2))


if __name__ == "__main__":
    main()

