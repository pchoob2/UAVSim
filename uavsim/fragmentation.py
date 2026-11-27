"""Ownership-fragmentation experiment (Proposition 2).

The physical network, the candidate plans, and every parcel's cost are held fixed; only the
assignment of parcels to owners changes. Ownership structures are built from public data
(network blocks and the route options of the tuning instances), never from evaluation outcomes.
"""
import copy, itertools
from collections import Counter, defaultdict
import networkx as nx
import numpy as np


def reown(inst, groups):
    """Copy of `inst` in which each group (list of parcel ids) is held by one owner.
    Parcels not in any group keep their own owner. Costs theta_kt are unchanged; for TS-Clock the
    merged owner's single private number is the mean cost of its parcels and the public profile
    phi_kt = theta_kt / theta_o carries the differences among its parcels."""
    new = copy.copy(inst)
    owner_of = dict(inst.owner_of)
    for g, grp in enumerate(groups):
        for k in grp: owner_of[k] = 2000 + g
    owners = defaultdict(list)
    for k, o in owner_of.items(): owners[o].append(k)
    theta_owner, phi = {}, {}
    for o, ks in owners.items():
        theta_owner[o] = float(np.mean([inst.theta_owner[inst.owner_of[k]] for k in ks]))
    for (k, t), th in inst.theta.items():
        phi[(k, t)] = th / theta_owner[owner_of[k]]
    new.owner_of, new.owners, new.theta_owner, new.phi = owner_of, dict(owners), theta_owner, phi
    return new


def route_option_sets(inst):
    """For each request, the distinct parcel sets of its private route options."""
    per_req = defaultdict(set)
    for p in inst.plans:
        for op in p['routes']:
            ks = frozenset(k for (k, t) in op['use'])
            if ks: per_req[(id(inst), op['req'])].add(ks)
    return per_req


def pair_scores(instances):
    """Complement score: number of route options containing both parcels.
    Substitute score: number of requests with one parcel in some option and the other in a
    different option, never together in one option."""
    comp, subs = Counter(), Counter()
    for inst in instances:
        for opts in route_option_sets(inst).values():
            together = set()
            for ks in opts:
                for a, b in itertools.combinations(sorted(ks), 2):
                    comp[(a, b)] += 1; together.add((a, b))
            appear = sorted(set().union(*opts))
            for a, b in itertools.combinations(appear, 2):
                if (a, b) not in together: subs[(a, b)] += 1
    return comp, subs


def matched_pairs(score, against=None):
    """Maximum-weight matching of parcels into pairs. With `against`, the weight is the excess of
    `score` over `against` (pairs that appear more often as alternatives than together)."""
    G = nx.Graph()
    for (a, b), w in score.items():
        if against is not None: w = w - against.get((a, b), 0)
        if w > 0: G.add_edge(a, b, weight=w)
    return [sorted(e) for e in nx.max_weight_matching(G)]


def structures(net, tuning_instances):
    """Ownership structures used in the paper."""
    comp, subs = pair_scores(tuning_instances)
    blocks = defaultdict(list)
    for p in net.parcels: blocks[getattr(p, 'block', ('x', p.pid))].append(p.pid)
    return {
        'Individual (30 owners)': [],
        'Same-route pairs': matched_pairs(comp),
        'Alternative-route pairs': matched_pairs(subs, against=comp),
        'Block associations': [v for v in blocks.values() if len(v) > 1],
        'Single owner': [[p.pid for p in net.parcels]],
    }
