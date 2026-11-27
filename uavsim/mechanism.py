"""TS-VCG mechanism and benchmark mechanisms (B1-B6).

The winner-determination problem (IP 8) is solved with scipy.optimize.milp (HiGHS)
here; the paper's runs use CPLEX via the same matrix (swap `solve_wdp`)."""
import time
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds, linprog
from scipy.sparse import lil_matrix, csr_matrix
from .instance import cap_use


class WDP:
    """Precomputed matrices for repeated solves (removal of carriers/owners)."""
    def __init__(self, inst, bids=None, reserves=None):
        self.inst = inst
        P = inst.plans
        self.bids = np.array([p['value'] for p in P]) if bids is None else np.asarray(bids, float)
        self.R = inst.theta if reserves is None else reserves
        res = sorted({r for p in P for r in cap_use(p)})
        self.res_index = {r: k for k, r in enumerate(res)}
        self.carrier = np.array([p['carrier'] for p in P])
        nP, nI, nR = len(P), len(inst.carriers), len(res)
        A = lil_matrix((nI + nR, nP))
        self.cost = np.zeros(nP)
        self.plan_owners = []
        for j, p in enumerate(P):
            A[p['carrier'], j] = 1
            owners = set()
            for r, c in cap_use(p).items():
                A[nI + self.res_index[r], j] = c
            for r, c in p['use'].items():
                self.cost[j] += self.R[r] * c
                owners.add(inst.owner_of[r[0]])
            self.plan_owners.append(owners)
        self.A = csr_matrix(A)
        self.ub = np.concatenate([np.ones(nI), np.full(nR, inst.cfg.capacity)])
        self.net = self.bids - self.cost          # net bids beta_ij

    def solve(self, drop_carrier=None, drop_owner=None, exclude=None):
        ub = np.ones(len(self.net))
        ub[self.net <= 0] = 0                      # never optimal to select nonpositive net bids
        if drop_carrier is not None: ub[self.carrier == drop_carrier] = 0
        if drop_owner is not None:
            for j, ow in enumerate(self.plan_owners):
                if drop_owner in ow: ub[j] = 0
        if exclude is not None: ub[list(exclude)] = 0
        if ub.sum() == 0:
            return 0.0, np.zeros(len(ub))
        r = milp(-self.net, integrality=np.ones(len(ub)), bounds=Bounds(0, ub),
                 constraints=LinearConstraint(self.A, -np.inf, self.ub), options=dict(disp=False, mip_rel_gap=0.0))
        x = np.round(r.x)
        return float(self.net @ x), x


def ts_vcg(inst, bids=None, reserves=None):
    t0 = time.perf_counter()
    w = WDP(inst, bids, reserves)
    W, x = w.solve()
    t1 = time.perf_counter()
    win = np.where(x > 0.5)[0]
    X = {i: 0.0 for i in inst.carriers}; U_c = {i: 0.0 for i in inst.carriers}
    for j in win:
        i = w.carrier[j]
        Wi, _ = w.solve(drop_carrier=i)
        U_c[i] = W - Wi
        X[i] = w.bids[j] - U_c[i]
    used = {}
    for j in win:
        for r, c in inst.plans[j]['use'].items(): used[r] = used.get(r, 0) + c
    used_owners = {inst.owner_of[r[0]] for r in used}
    Pi = {o: 0.0 for o in inst.owners}; U_o = {o: 0.0 for o in inst.owners}
    for o in used_owners:
        Wo, _ = w.solve(drop_owner=o)
        U_o[o] = W - Wo
        Pi[o] = sum(w.R[r] * c for r, c in used.items() if inst.owner_of[r[0]] == o) + U_o[o]
    t2 = time.perf_counter()
    return dict(W_rep=W, x=x, win=win, X=X, Pi=Pi, U_c=U_c, U_o=U_o, used=used, wdp=w,
                subsidy=sum(Pi.values()) - sum(X.values()), t_step1=t1 - t0, t_total=t2 - t0)


def true_outcome(inst, win, X, Pi):
    """Evaluate an outcome with TRUE values/costs."""
    val = {i: 0.0 for i in inst.carriers}; used = {}
    for j in win:
        p = inst.plans[j]; val[p['carrier']] += p['value']
        for r, c in p['use'].items(): used[r] = used.get(r, 0) + c
    ocost = {o: 0.0 for o in inst.owners}
    for r, c in used.items(): ocost[inst.owner_of[r[0]]] += inst.theta[r] * c
    u_c = {i: val[i] - X.get(i, 0.0) for i in inst.carriers}
    u_o = {o: Pi.get(o, 0.0) - ocost[o] for o in inst.owners}
    welfare = sum(val.values()) - sum(ocost.values())
    return dict(welfare=welfare, carrier_surplus=sum(u_c.values()), owner_surplus=sum(u_o.values()),
                subsidy=sum(Pi.values()) - sum(X.values()), u_c=u_c, u_o=u_o, n_served=len(win))


# ----------------------------------------------------------------- benchmarks
def _greedy(inst, order, price_of, avail):
    """Carriers in `order` take their best plan given per-resource prices among available resources."""
    win, X, Pi = [], {}, {}
    load = {}
    by_c = {}
    for j, p in enumerate(inst.plans): by_c.setdefault(p['carrier'], []).append(j)
    for i in order:
        best, bj = 0.0, None
        for j in by_c.get(i, []):
            p = inst.plans[j]
            if any(not avail(r) or load.get(r, 0) + c > inst.cfg.capacity for r, c in cap_use(p).items()):
                continue
            s = p['value'] - sum(price_of(r) * c for r, c in p['use'].items())
            if s > best: best, bj = s, j
        if bj is not None:
            win.append(bj); p = inst.plans[bj]
            X[i] = sum(price_of(r) * c for r, c in p['use'].items())
            for r, c in cap_use(p).items():
                load[r] = load.get(r, 0) + c
            for r, c in p['use'].items():
                o = inst.owner_of[r[0]]; Pi[o] = Pi.get(o, 0.0) + price_of(r) * c
    return win, X, Pi


def release_order(inst):
    first = {}
    for q in inst.requests: first[q['carrier']] = min(first.get(q['carrier'], 1e18), q['release'])
    return sorted(inst.carriers, key=lambda i: first.get(i, 0))


def b2_fcfs(inst):
    """First-come-first-served at owners' reserves (pay-as-ask)."""
    return _greedy(inst, release_order(inst), lambda r: inst.theta[r], lambda r: True)


def b3_posted(inst, grid=np.linspace(0.05, 1.5, 30)):
    """Uniform posted price per flight; owners offer slots with cost <= price; FCFS order.
    The price is chosen ex post to maximize welfare (an optimistic benchmark)."""
    best = None
    for p in grid:
        win, X, Pi = _greedy(inst, release_order(inst), lambda r: p, lambda r: inst.theta[r] <= p)
        out = true_outcome(inst, win, X, Pi)
        if best is None or out['welfare'] > best[0]['welfare']:
            best = (out, win, X, Pi, p)
    return best


def b4_pay_as_bid(inst, res):
    """Efficient allocation; carriers pay bids, owners receive reports."""
    w = res['wdp']
    X = {i: 0.0 for i in inst.carriers}
    for j in res['win']: X[w.carrier[j]] = w.bids[j]
    Pi = {o: 0.0 for o in inst.owners}
    for r, c in res['used'].items(): Pi[inst.owner_of[r[0]]] += w.R[r] * c
    return X, Pi


def b5_one_sided(inst, res):
    """Carrier VCG payments; owners paid their reports."""
    w = res['wdp']
    Pi = {o: 0.0 for o in inst.owners}
    for r, c in res['used'].items(): Pi[inst.owner_of[r[0]]] += w.R[r] * c
    return dict(res['X']), Pi


def b6_stable_min_subsidy(inst, res):
    """Efficient allocation + carrier VCG; owner payments minimize subsidy s.t. owner IR
    (at reports) and stability for every submitted plan; unused owners paid 0."""
    w = res['wdp']
    cost_o = {o: 0.0 for o in inst.owners}
    for r, c in res['used'].items(): cost_o[inst.owner_of[r[0]]] += w.R[r] * c
    O = sorted(o for o in inst.owners if cost_o[o] > 0)
    idx = {o: k for k, o in enumerate(O)}
    # variables: rent_o = Pi_o - cost_o >= 0 ; minimize sum rent
    A, b = [], []
    for j, p in enumerate(inst.plans):
        need = w.net[j] - res['U_c'][p['carrier']]
        if need <= 1e-9: continue
        row = np.zeros(len(O))
        for o in w.plan_owners[j]:
            if o in idx: row[idx[o]] = 1
        if row.sum() == 0:
            return None      # infeasible: blocking plan involves only unused owners
        A.append(-row); b.append(-need)
    if not O:
        return dict(res['X']), {o: 0.0 for o in inst.owners}
    r = linprog(np.ones(len(O)), A_ub=np.array(A) if A else None, b_ub=np.array(b) if b else None,
                bounds=[(0, None)] * len(O), method='highs')
    Pi = {o: 0.0 for o in inst.owners}
    for o in O: Pi[o] = cost_o[o] + r.x[idx[o]]
    return dict(res['X']), Pi


def blocking(inst, res):
    """Plans that block the TS-VCG outcome (Definition 2) under truthful reports."""
    w = res['wdp']; gaps = []
    for j, p in enumerate(inst.plans):
        if j in set(res['win']): continue
        gap = w.net[j] - res['U_c'][p['carrier']] - sum(res['U_o'][o] for o in w.plan_owners[j])
        if gap > 1e-9: gaps.append(gap)
    return gaps
