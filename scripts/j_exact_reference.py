"""Exhaust a named archive-derived reference catalog under a fixed evaluation roster."""
import argparse
from itertools import product
import json
from math import lcm
from pathlib import Path

import numpy as np

from recodit.gt_prefix import certificate_paths
from recodit.official_coco import evaluate, ordered
from recodit.operators import correspondence, iou, xyxy


def extent(values):
    return [float(np.min(values)), float(np.max(values))]


def diff(a, b):
    return [a[0]-b[1], a[1]-b[0]]


def hull(ranges):
    return [min(edge[0] for edge in ranges), max(edge[1] for edge in ranges)]


def rank_keys(state, eval_slots, ref_img, included, grid):
    scores = np.r_[state[..., 4][eval_slots], state[ref_img, included, 4]]
    # Retain every original image–slot tie key, including reference-only entries.
    ids = np.r_[np.flatnonzero(eval_slots), ref_img*state.shape[1]+included]
    position = np.empty(len(ids), dtype=np.int64)
    position[np.lexsort((ids, -scores))] = np.arange(len(ids))
    return position[:eval_slots.sum()] * (grid//(len(ids)-1))


def check_known_answer():
    # Two detections share a first GT and cannot reach a second GT.
    boxes = np.array([[[.25,.25,.2,.2],[.25,.25,.2,.2]]])
    gt = [np.array([[.15,.15,.35,.35],[.6,.6,.8,.8]])]
    overlap = [iou(xyxy(boxes[0]), gt[0])]
    ranks = np.array([[0,1]])
    paths, _ = certificate_paths(ranks,np.zeros_like(ranks),np.ones_like(ranks),
                                 np.array([[0,1]]),overlap,k=2)
    assert paths['A5'][0] > paths['A3'][0]
    assert paths['A5'][1] < paths['A3'][1]
    ap = [evaluate(boxes,a,gt,cap=2)[0] for a in (-ranks,ranks)]
    assert np.isclose(ap[0], ap[1], atol=1e-10)
    assert paths['A5'][0]-1e-10 <= min(ap) <= max(ap) <= paths['A5'][1]+1e-10
    return dict(paths=paths, observed_AP=ap)


