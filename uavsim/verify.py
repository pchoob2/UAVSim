"""Verification run for the final manuscript.

Logs the status and the achieved relative optimality gap of every integer program solved by TS-VCG and TS-Clock
(solver tolerance mip_rel_gap = 0), and checks that the saved results reproduce.

    python -m uavsim.verify main        # all evaluation instances of the main comparison (E2)
    python -m uavsim.verify incentives  # misreport and collusion tests (E4, E4b, E7)
"""
import json, os, sys
import numpy as np
from . import mechanism as M, clock as C, run_experiments as R

LOG = []


def _wrap(mod, tag):
    orig = mod.milp
    def w(*a, **k):
        r = orig(*a, **k)
        LOG.append((tag, int(r.status), float(getattr(r, 'mip_gap', np.nan) or 0.0)))
        return r
    mod.milp = w


def _summary():
    st = {}
    for tag in sorted({t for t, _, _ in LOG}):
        rows = [(s, g) for t, s, g in LOG if t == tag]
        st[tag] = dict(solves=len(rows), non_optimal=sum(s != 0 for s, _ in rows), max_gap=max(g for _, g in rows))
    return st


def main_check():
    saved = json.load(open(os.path.join(R.OUT, 'E2_benchmarks.json')))
    S = {(r['scenario'], r['seed'], r['mech']): r for r in saved}
    dW, dP, dC0, dCB = [], [], [], []
    for sc in ['moderate', 'congested']:
        for s in sorted({r['seed'] for r in saved}):
            inst = R.real_instance(s, sc)
            res = M.ts_vcg(inst); fb = M.true_outcome(inst, res['win'], res['X'], res['Pi'])
            dW.append(abs(fb['welfare'] - S[(sc, s, 'TS-VCG')]['welfare'])); dP.append(abs(fb['subsidy'] - S[(sc, s, 'TS-VCG')]['subsidy']))
            c0 = R._outcome(inst, C.da_clock(inst, B=0.0, **R.CLOCK_KW))
            cb = R._outcome(inst, C.da_clock(inst, B=R.historical_welfare(sc), **R.CLOCK_KW))
            dC0.append(abs(c0['welfare'] - S[(sc, s, 'Clock (B=0)')]['welfare']))
            dCB.append(abs(cb['welfare'] - S[(sc, s, 'Clock (B=Wbar)')]['welfare']))
            print('verify', sc, s, flush=True)
    out = dict(solver=_summary(), instances=len(dW), max_abs_diff=dict(W_star=max(dW), vcg_subsidy=max(dP),
               clock_B0_welfare=max(dC0), clock_Bbar_welfare=max(dCB)))
    json.dump(out, open(os.path.join(R.OUT, 'verification_main.json'), 'w'), indent=1)
    print(out)


def incentives_check():
    orig = R._save
    R._save = lambda name, obj: orig(name + '_verify', obj)
    R.E4_misreports(range(5)); R.E4b_misreports_extended(range(5)); R.E7_collusion(range(5))
    R._save = orig
    diffs = {}
    for n, key in [('E4_misreports', 'gain'), ('E4b_misreports_extended', 'gain'), ('E7_collusion', 'joint_gain')]:
        a = json.load(open(os.path.join(R.OUT, n + '.json'))); b = json.load(open(os.path.join(R.OUT, n + '_verify.json')))
        diffs[n] = dict(rows=len(a), rows_verify=len(b), max_abs_diff=max(abs(x[key] - y[key]) for x, y in zip(a, b)))
    out = dict(solver=_summary(), reproduce=diffs)
    json.dump(out, open(os.path.join(R.OUT, 'verification_incentives.json'), 'w'), indent=1)
    print(out)


if __name__ == '__main__':
    _wrap(M, 'TS-VCG and benchmarks'); _wrap(C, 'TS-Clock')
    (incentives_check if sys.argv[-1] == 'incentives' else main_check)()
