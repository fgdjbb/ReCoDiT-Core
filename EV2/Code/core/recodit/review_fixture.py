"""Generate a stable two-image example and verify partitioned AP bounds."""
import argparse
import json
from pathlib import Path

import numpy as np

from certify import stages
from replay import ObservedReplay
from strict_branch import certify_tree
from recodit.exact_ap import difference
from recodit.scoring import native_library


def make_fixture():
    rank = np.array([[3,4],[0,1]])
    shifts = np.array([[[2,2],[2,0]],[[1,2],[0,0]]])
    origin = np.array([[False,False],[False,True]])
    geometry = [np.array([[.8],[.0]]),np.empty((2,0))]
    return (rank,shifts,origin),geometry


def verify(library):
    arm,geometry = make_fixture()
    choices = [(),*((i,) for i in range(len(arm[1])))]
    observed = [ObservedReplay(*arm,geometry,lib,cap=1) for lib in (None,library)]
    aps = [[profile.evaluate_j10(s) for s in choices] for profile in observed]
    assert aps[0] == aps[1]
    label_checks = {"excluded": [(), (1,)], "included": [(0,)]}
    parent = stages(arm,geometry,(0,1),1,mode="A6-Quota",cap=1)[0]
    leaves = []
    for state,domain in label_checks.items():
        forced = (0,) if state == "included" else ()
        interval = stages(arm,geometry,(1,),1,forced,mode="A6-Quota",cap=1)[0]
        tightened = (max(parent[0], interval[0]), min(parent[1], interval[1]))
        for selected in domain:
            value = aps[0][choices.index(selected)]
            assert tightened[0] <= value <= tightened[1]
            both = difference(tightened, tightened)
            assert both[0] <= 0 <= both[1]
        leaves.append(tightened)
    lower,upper = min(b[0] for b in leaves),max(b[1] for b in leaves)
    assert parent[0] <= lower <= min(aps[0]) <= max(aps[0]) <= upper <= parent[1]
    tree = certify_tree((arm,arm),geometry,(0,1),1,mode="A6-Quota",
                        node_cap=3,image_cap=1)
    assert tree["legal"] == tree["unresolved"] == 3 and tree["visited"] == 3
    assert tree["interval"][0] <= 0 <= tree["interval"][1]
    return {"rank":arm[0].tolist(),"batches":arm[1].tolist(),"origins":arm[2].tolist(),
            "overlaps":[ov.tolist() for ov in geometry],"cap":1,"budget":1,
            "enumerated":choices,"ap":[str(ap) for ap in aps[0]],
            "leaf_hull":[str(lower),str(upper)]}


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    opts=parser.parse_args()
    result=verify(native_library(opts.library))
    opts.out.write_text(json.dumps(result,indent=2)+"\n")
    print("Generated fixture: 3 complete choices, identical native/Python AP, exhaustive branch hull")
