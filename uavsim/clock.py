"""Two-sided deferred-acceptance (DA) clock auction with a subsidy budget B.

Single-parameter types: carrier i has value of time w_i ($ per effective minute saved),
plan (i,j) saves g_ij effective minutes (computed by the platform), so v_ij = w_i g_ij.
Owner o has per-flight cost theta_o, scaled by a public slot profile phi_kt.

Carriers face ascending prices p_i ($/min); owners face descending offers q_o ($/flight).
Each participant only decides to stay or exit; exit is final. At termination every active
carrier is served by a feasible plan that uses only active owners, carriers pay p_i g_ij,
owners receive q_o * phi * flights, and the deficit does not exceed B.
Prices move according to a rule that depends only on the auction history, so staying
while the price is acceptable is a dominant strategy (Milgrom and Segal, 2020)."""
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import lil_matrix, csr_matrix
from .instance import cap_use


def _assign(inst, active_c, active_o, p, q, plan_owner_sets, res_index, owner_penalty=0.0, weight=None):
    """Among plans of active carriers that use only active owners, maximize the number of
    served carriers, breaking ties by budget contribution at current prices."""
    P = inst.plans
    cand = [j for j, pl in enumerate(P) if pl['carrier'] in active_c and plan_owner_sets[j] <= active_o]
    if not cand:
        return {}
    carriers = sorted({P[j]['carrier'] for j in cand}); ci = {c: k for k, c in enumerate(carriers)}
    res = sorted({r for j in cand for r in cap_use(P[j])}); ri = {r: k for k, r in enumerate(res)}
    A = lil_matrix((len(carriers) + len(res), len(cand)))
    obj = np.zeros(len(cand))
    for k, j in enumerate(cand):
        pl = P[j]; A[ci[pl['carrier']], k] = 1
        pay_o = 0.0
        for r, c in cap_use(pl).items():
            A[len(carriers) + ri[r], k] = c
        for r, c in pl['use'].items():
            pay_o += q[inst.owner_of[r[0]]] * inst.phi[r] * c
        contrib = p[pl['carrier']] * pl['g'] - pay_o
        # priority of serving the plan: 1 per carrier ('count') or a public weight (e.g., effective time saving);
        # budget contribution at current prices breaks ties
        wgt = 1.0 if weight is None else weight(pl)
        obj[k] = 1000.0 * wgt + np.clip(contrib, -999, 999) * 0.1 - owner_penalty * len(plan_owner_sets[j])
    ub = np.concatenate([np.ones(len(carriers)), np.full(len(res), inst.cfg.capacity)])
    r = milp(-obj, integrality=np.ones(len(cand)), bounds=Bounds(0, 1),
             constraints=LinearConstraint(csr_matrix(A), -np.inf, ub), options=dict(disp=False, mip_rel_gap=0.0))
    x = np.round(r.x)
    return {P[j]['carrier']: j for k, j in enumerate(cand) if x[k] > 0.5}


def da_clock(inst, B=0.0, dp=0.03, dq=0.005, max_rounds=40000, contested_rule=True, p_mult=1.15, q0_mult=1.2, w_report=None, th_report=None, owner_penalty=0.0, q0_rule='prior', freeze=False, uniform_q=False, q0_z=2.326, priority='count', p_cap=10.0):
    P = inst.plans
    w = {i: inst.carrier_type[i]['w'] for i in inst.carriers}           # private (used only for exit decisions)
    th = dict(inst.theta_owner)                                           # private
    if w_report: w.update(w_report)          # misreport test: participant exits by a false threshold
    if th_report: th.update(th_report)
    plan_owner_sets = [frozenset(inst.owner_of[r[0]] for r in pl['use']) for pl in P]
    has_plan = {pl['carrier'] for pl in P}
    by_carrier = {}
    for k, pl in enumerate(P): by_carrier.setdefault(pl['carrier'], []).append(k)
    active_c = {i for i in inst.carriers if i in has_plan}
    if q0_rule == 'max':
        q0 = max(inst.theta_owner.values()) * q0_mult + 0.1                # public upper bound on owner cost
    else:                                                                   # 'prior': 99th pct of the public cost prior
        cfg = inst.cfg; sg = cfg.theta_sigma
        q0 = max(cfg.theta_mean.values()) * cfg.theta_scale * np.exp(q0_z * sg - sg * sg / 2)   # q0_z: quantile of the public prior                                     # public upper bound on owner cost
    active_o = set(inst.owners)
    p = {i: 0.0 for i in inst.carriers}; q = {o: q0 for o in inst.owners}
    # public priority weights for the tentative allocation (depend only on public data)
    if priority == 'count':
        weight = None
    elif priority == 'g':                      # effective time saving of the plan (minutes), normalized
        gbar = np.mean([pl['g'] for pl in P]) or 1.0
        weight = lambda pl: pl['g'] / gbar
    elif priority == 'class':                  # expected value under the public prior of the carrier's service class
        from .instance import REQUEST_TYPES
        cm = {i: np.mean(REQUEST_TYPES[inst.carrier_type[i]['type']]['gamma']) for i in inst.carriers}
        vbar = np.mean([cm[pl['carrier']] * pl['g'] for pl in P]) or 1.0
        weight = lambda pl: cm[pl['carrier']] * pl['g'] / vbar
    else:
        raise ValueError(priority)
    assign = {}
    for rnd in range(max_rounds):
        # exits: truthful behaviour = stay iff price acceptable
        active_c = {i for i in active_c if w[i] >= p[i]}
        active_c = {i for i in active_c if p[i] <= p_cap}      # public price cap: carriers above it are rejected
        active_o = {o for o in active_o if q[o] >= th[o]}
        assign = _assign(inst, active_c, active_o, p, q, plan_owner_sets, None, owner_penalty, weight)
        # carriers with no feasible plan among active owners are rejected (history-based rule)
        feasible_c = {P[j]['carrier'] for j, s in enumerate(plan_owner_sets) if s <= active_o}
        active_c &= feasible_c
        unserved = active_c - set(assign)
        if unserved:
            # contested carriers: the unserved ones plus served carriers whose plan shares a
            # resource with some plan of an unserved carrier; all contested prices rise together
            contested_res = {r for j, pl in enumerate(P) if pl['carrier'] in unserved
                             and plan_owner_sets[j] <= active_o for r in cap_use(pl)}
            contested = set(unserved) | ({i for i, j in assign.items() if contested_res & set(cap_use(P[j]))} if contested_rule else set())
            for i in contested: p[i] += dp
            continue
        used = {}
        for i, j in assign.items():
            for r, c in P[j]['use'].items(): used[r] = used.get(r, 0) + c
        revenue = sum(p[i] * P[j]['g'] for i, j in assign.items())
        cost = sum(q[inst.owner_of[r[0]]] * inst.phi[r] * c for r, c in used.items())
        if revenue - cost >= -B - 1e-9:
            break
        if uniform_q:                       # one common per-flight offer for all owners
            for o in q: q[o] *= (1 - dq)
        # deficit: act on the plans that lose money at current prices
        for i, j in assign.items():
            pay_o = sum(q[inst.owner_of[r[0]]] * inst.phi[r] * c for r, c in P[j]['use'].items())
            if p[i] * P[j]['g'] < pay_o:
                p[i] = max(p[i] + dp, p[i] * p_mult)
                if uniform_q:
                    continue
                for o in plan_owner_sets[j]:
                    if freeze:
                        # freeze owners that carrier i cannot route around with currently active owners
                        alt = any(P[k]['carrier'] == i and o not in plan_owner_sets[k] and plan_owner_sets[k] <= active_o
                                  for k in by_carrier[i])
                        if not alt: continue
                    q[o] *= (1 - dq)
    # outcome
    X = {i: 0.0 for i in inst.carriers}; Pi = {o: 0.0 for o in inst.owners}
    for i, j in assign.items():
        X[i] = p[i] * P[j]['g']
        for r, c in P[j]['use'].items():
            o = inst.owner_of[r[0]]; Pi[o] += q[o] * inst.phi[r] * c
    return dict(win=list(assign.values()), X=X, Pi=Pi, rounds=rnd + 1)
