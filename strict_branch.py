"""Bounded shared inclusion/exclusion using exact rational node certificates."""
from math import comb

from certify import stages
from recodit.exact_ap import difference, margin_status


def certify_tree(arms, overlaps, batch_order, budget, *, mode="A6-LocalTopK",
                 node_cap=7, margin="1", image_cap=100):
    if budget < 0 or node_cap < 1 or len(set(batch_order)) != len(batch_order):
        raise ValueError("invalid shared branch domain")
    if len(arms) != 2:
        raise ValueError("expected the baseline and comparison arms")

    def inspect(included, free, parent=None):
        bounds = [stages(arm,overlaps,free,budget,included,mode,cap=image_cap)[0]
                  for arm in arms]
        interval = difference(bounds[1],bounds[0])
        if parent is not None:
            interval = (max(interval[0],parent[0]),min(interval[1],parent[1]))
        if interval[0] > interval[1]:
            raise ArithmeticError("a nonempty branch has inconsistent bounds")
        return included,free,interval

    def mass(node):
        chosen,free,_ = node
        return sum(comb(len(free),k) for k in range(min(budget-len(chosen),len(free))+1))

    active = [inspect((),tuple(batch_order))]
    legal = mass(active[0])
    visited = 1
    while visited + 2 <= node_cap:
        candidates = [(i,node) for i,node in enumerate(active)
                      if len(node[0]) < budget and node[1]]
        if not candidates:
            break
        index,(chosen,free,parent) = max(candidates,key=lambda item:item[1][2][1])
        pivot,*rest = free
        active[index:index+1] = [inspect(chosen,tuple(rest),parent),
                                 inspect(tuple(sorted((*chosen,pivot))),tuple(rest),parent)]
        visited += 2
    if sum(map(mass,active)) != legal:
        raise ArithmeticError("leaf domains do not partition the root")
    covered = sum(mass(leaf) for leaf in active if margin_status(leaf[2],margin) == -1)
    return dict(interval=(min(n[2][0] for n in active),max(n[2][1] for n in active)),
                visited=visited,leaves=active,legal=legal,certified=covered,unresolved=legal-covered)
