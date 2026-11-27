"""Run all numerical experiments of the paper and write results/*.json.

    python -m uavsim.run_experiments            # full design
    python -m uavsim.run_experiments --quick    # fewer seeds (for testing)
    python -m uavsim.run_experiments --only E1 E3

Then `python -m uavsim.make_figures` draws every figure from results/.
"""
import argparse, json, os, random, time
import numpy as np
from .network import load_river_north, synthetic_cbd
from .instance import Config, build_instance
from . import mechanism as M
from .clock import da_clock

OUT = os.path.join(os.path.dirname(__file__), 'results')
# clock-auction rules, chosen on tuning instances (seeds 100-103) disjoint from evaluation seeds
CLOCK_KW = dict(uniform_q=True, dq=0.01, p_mult=1.02, dp=0.03)
TUNING_SEEDS = range(100, 104)
_POSTED = {}


def posted_price(scenario):
    """Uniform per-flight price calibrated on the tuning instances (out-of-sample for evaluation)."""
    if scenario not in _POSTED:
        grid = np.linspace(0.05, 1.5, 30); score = np.zeros(len(grid))
        for s in TUNING_SEEDS:
            inst = real_instance(s, scenario)
            res = M.ts_vcg(inst); W = M.true_outcome(inst, res['win'], res['X'], res['Pi'])['welfare']
            for k, pr in enumerate(grid):
                win, X, Pi = M._greedy(inst, M.release_order(inst), lambda r: pr, lambda r: inst.theta[r] <= pr)
                score[k] += M.true_outcome(inst, win, X, Pi)['welfare'] / W
        _POSTED[scenario] = float(grid[int(np.argmax(score))])
    return _POSTED[scenario]

# carriers A-F of the worked example (paper Figure 3); service classes are assumptions
WORKED = [dict(carrier=0, o='A_Orig', d='A_Dest', type='medical'),
          dict(carrier=1, o='B_Orig', d='B_Dest', type='food'),
          dict(carrier=2, o='C_Orig', d='C_Dest', type='food'),
          dict(carrier=3, o='D_Orig', d='D_Dest', type='parcel'),
          dict(carrier=4, o='E_Orig', d='E_Dest', type='medical'),
          dict(carrier=5, o='F_Orig', d='F_Dest', type='parcel')]


def _save(name, obj):
    os.makedirs(OUT, exist_ok=True)
    json.dump(obj, open(os.path.join(OUT, name + '.json'), 'w'), indent=1, default=float)


def _outcome(inst, o):
    return M.true_outcome(inst, o['win'], o['X'], o['Pi'])


def _summary(out, W):
    return dict(welfare=out['welfare'], eff=out['welfare'] / W if W > 0 else np.nan, subsidy=out['subsidy'],
                sub_rel=out['subsidy'] / W if W > 0 else np.nan, cs=out['carrier_surplus'],
                os=out['owner_surplus'], served=out['n_served'])


_WBAR = {}


def historical_welfare(scenario):
    """Mean first-best welfare on the tuning instances: a budget reference the platform can know in advance,
    independent of the reports of the participants in any evaluation instance."""
    if scenario not in _WBAR:
        ws = []
        for s in TUNING_SEEDS:
            inst = real_instance(s, scenario)
            res = M.ts_vcg(inst); ws.append(M.true_outcome(inst, res['win'], res['X'], res['Pi'])['welfare'])
        _WBAR[scenario] = float(np.mean(ws))
    return _WBAR[scenario]


def real_instance(seed, scenario='congested', n_carriers=40, **kw):
    return build_instance(load_river_north(seed=seed), Config(n_carriers=n_carriers, seed=1000 + seed, scenario=scenario, **kw))


# ------------------------------------------------------------------ experiments
def E1_worked_example():
    """Six carriers A-F on the paper network (congested corridors)."""
    net = load_river_north(seed=0)
    inst = build_instance(net, Config(scenario='congested', seed=7, max_plans=3, dep_offsets=(0,)), fixed=WORKED)
    res = M.ts_vcg(inst); fb = M.true_outcome(inst, res['win'], res['X'], res['Pi'])
    clk = da_clock(inst, B=0.0, **CLOCK_KW); oc = _outcome(inst, clk)
    G = net.G; lab = lambda n: G.nodes[n].get('label', n)
    plans = []
    for j, p in enumerate(inst.plans):
        req = inst.requests[[q['carrier'] for q in inst.requests].index(p['carrier'])]
        r = p['routes'][0]
        parcels = []
        for a, b in zip(r['path'], r['path'][1:]):
            for pid, _ in G[a][b]['parcels']:
                l = net.parcels[pid].label
                if l not in parcels: parcels.append(l)
        plans.append(dict(carrier='ABCDEF'[p['carrier']], plan=j, parcels=parcels, path=[lab(n) for n in r['path']],
                          path_nodes=[int(n) for n in r['path']],
                          time_min=r['time'] / 60, public_time_min=req['pub_time'] / 60, value=p['value'],
                          net_value=p['value'] - sum(inst.theta[k] * c for k, c in p['use'].items()),
                          win_vcg=bool(j in set(res['win'])), win_clock=bool(j in set(clk['win']))))
    _save('E1_worked_example', dict(
        plans=plans,
        carriers={'ABCDEF'[i]: dict(w=inst.carrier_type[i]['w'], type=inst.carrier_type[i]['type'],
                                    X_vcg=res['X'][i], U_vcg=res['U_c'][i], X_clock=clk['X'][i]) for i in inst.carriers},
        owners={net.parcels[ps[0]].label: dict(theta=inst.theta_owner[o], Pi_vcg=res['Pi'][o], U_vcg=res['U_o'][o],
                                               Pi_clock=clk['Pi'][o]) for o, ps in inst.owners.items()},
        vcg=_summary(fb, fb['welfare']), clock=_summary(oc, fb['welfare'])))


def E2_benchmarks(seeds):
    rows = []
    for sc in ['moderate', 'congested']:
        for s in seeds:
            inst = real_instance(s, sc)
            res = M.ts_vcg(inst); fb = M.true_outcome(inst, res['win'], res['X'], res['Pi']); W = fb['welfare']
            outs = {'TS-VCG': fb,
                    'Clock (B=0)': _outcome(inst, da_clock(inst, B=0.0, **CLOCK_KW)),
                    'Clock (B=Wbar)': _outcome(inst, da_clock(inst, B=historical_welfare(sc), **CLOCK_KW)),
                    'Pay-as-bid': M.true_outcome(inst, res['win'], *M.b4_pay_as_bid(inst, res)),
                    'One-sided VCG': M.true_outcome(inst, res['win'], *M.b5_one_sided(inst, res)),
                    'FCFS': M.true_outcome(inst, *M.b2_fcfs(inst)),
                    'Posted price (oracle)': M.b3_posted(inst)[0],
                    'Posted price': (lambda pr: M.true_outcome(inst, *M._greedy(inst, M.release_order(inst), lambda r: pr,
                                                                               lambda r: inst.theta[r] <= pr)))(posted_price(sc)),
                    'Public only': dict(welfare=0.0, subsidy=0.0, carrier_surplus=0.0, owner_surplus=0.0, n_served=0)}
            b6 = M.b6_stable_min_subsidy(inst, res)
            if b6: outs['Stable min-subsidy'] = M.true_outcome(inst, res['win'], *b6)
            for k, o in outs.items():
                rows.append(dict(scenario=sc, seed=s, mech=k, W_star=W, **_summary(o, W)))
            rows.append(dict(scenario=sc, seed=s, mech='_meta', W_star=W, blocking=len(M.blocking(inst, res)),
                             runtime_vcg=res['t_total'], runtime_step1=res['t_step1'], n_plans=len(inst.plans)))
            print('E2', sc, s, flush=True)
    _save('E2_benchmarks', rows)


def E3_frontier(seeds, Bs=(0, 0.25, 0.5, 1, 1.5, 2, 3)):
    rows = []
    for sc in ['moderate', 'congested']:
        for s in seeds:
            inst = real_instance(s, sc)
            res = M.ts_vcg(inst); fb = M.true_outcome(inst, res['win'], res['X'], res['Pi']); W = fb['welfare']
            rows.append(dict(scenario=sc, seed=s, B=None, mech='TS-VCG', Wbar=historical_welfare(sc), **_summary(fb, W)))
            for b in Bs:   # budget fixed in dollars before the auction: b x historical mean welfare
                Babs = b * historical_welfare(sc)
                rows.append(dict(scenario=sc, seed=s, B=b, B_abs=Babs, mech='Clock',
                                 **_summary(_outcome(inst, da_clock(inst, B=Babs, **CLOCK_KW)), W)))
            print('E3', sc, s, flush=True)
    _save('E3_frontier', rows)


def E4_misreports(seeds, factors=(0.5, 0.8, 1.25, 2.0), n_agents=4):
    """Utility gain from unilateral misreports (positive = profitable)."""
    rows = []; rng = random.Random(0)
    for s in seeds:
        inst = real_instance(s, 'congested')
        res = M.ts_vcg(inst); fb = M.true_outcome(inst, res['win'], res['X'], res['Pi'])
        clk = da_clock(inst, **CLOCK_KW); oc = _outcome(inst, clk)
        Bh = historical_welfare('congested'); ocb = _outcome(inst, da_clock(inst, B=Bh, **CLOCK_KW))
        pab = M.true_outcome(inst, res['win'], *M.b4_pay_as_bid(inst, res))
        winners = [inst.plans[j]['carrier'] for j in res['win']]
        used_o = [o for o in inst.owners if res['U_o'][o] > 0 or res['Pi'][o] > 0]
        for i in rng.sample(winners, min(n_agents, len(winners))):
            w = inst.carrier_type[i]['w']
            for f in factors:
                bids = [p['value'] * (f if p['carrier'] == i else 1) for p in inst.plans]
                r2 = M.ts_vcg(inst, bids=bids); o2 = M.true_outcome(inst, r2['win'], r2['X'], r2['Pi'])
                rows.append(dict(seed=s, side='carrier', mech='TS-VCG', factor=f, gain=o2['u_c'][i] - fb['u_c'][i]))
                p2 = M.true_outcome(inst, r2['win'], *M.b4_pay_as_bid(inst, r2))
                rows.append(dict(seed=s, side='carrier', mech='Pay-as-bid', factor=f, gain=p2['u_c'][i] - pab['u_c'][i]))
                c2 = _outcome(inst, da_clock(inst, w_report={i: w * f}, **CLOCK_KW))
                rows.append(dict(seed=s, side='carrier', mech='Clock (B=0)', factor=f, gain=c2['u_c'][i] - oc['u_c'][i]))
                c3 = _outcome(inst, da_clock(inst, B=Bh, w_report={i: w * f}, **CLOCK_KW))
                rows.append(dict(seed=s, side='carrier', mech='Clock (B=Wbar)', factor=f, gain=c3['u_c'][i] - ocb['u_c'][i]))
        for o in rng.sample(used_o, min(n_agents, len(used_o))):
            for f in factors:
                R = {r: (v * f if inst.owner_of[r[0]] == o else v) for r, v in inst.theta.items()}
                r2 = M.ts_vcg(inst, reserves=R); o2 = M.true_outcome(inst, r2['win'], r2['X'], r2['Pi'])
                rows.append(dict(seed=s, side='owner', mech='TS-VCG', factor=f, gain=o2['u_o'][o] - fb['u_o'][o]))
                b5 = M.true_outcome(inst, r2['win'], *M.b5_one_sided(inst, r2))
                b5_0 = M.true_outcome(inst, res['win'], *M.b5_one_sided(inst, res))
                rows.append(dict(seed=s, side='owner', mech='One-sided VCG', factor=f, gain=b5['u_o'][o] - b5_0['u_o'][o]))
                c2 = _outcome(inst, da_clock(inst, th_report={o: inst.theta_owner[o] * f}, **CLOCK_KW))
                rows.append(dict(seed=s, side='owner', mech='Clock (B=0)', factor=f, gain=c2['u_o'][o] - oc['u_o'][o]))
                c3 = _outcome(inst, da_clock(inst, B=Bh, th_report={o: inst.theta_owner[o] * f}, **CLOCK_KW))
                rows.append(dict(seed=s, side='owner', mech='Clock (B=Wbar)', factor=f, gain=c3['u_o'][o] - ocb['u_o'][o]))
        print('E4', s, flush=True)
    _save('E4_misreports', rows)


def E4b_misreports_extended(seeds, factors=(0.5, 0.8, 1.25, 2.0), n_agents=4, n_draws=5):
    """TS-VCG: (i) proportional misreports by losing carriers and owners with unused parcels;
    (ii) non-proportional misreports by winners and used owners (independent lognormal factor per plan / per resource)."""
    rows = []; rng = random.Random(1); nrng = np.random.default_rng(1)
    for s in seeds:
        inst = real_instance(s, 'congested')
        res = M.ts_vcg(inst); fb = M.true_outcome(inst, res['win'], res['X'], res['Pi'])
        winners = sorted({inst.plans[j]['carrier'] for j in res['win']})
        losers = sorted({p['carrier'] for p in inst.plans} - set(winners))
        used_o = [o for o in inst.owners if res['Pi'][o] > 0]
        unused_o = sorted({inst.owner_of[k] for p in inst.plans for (k, t) in p['use']} - set(used_o))
        for i in rng.sample(losers, min(n_agents, len(losers))):
            for f in factors:
                bids = [p['value'] * (f if p['carrier'] == i else 1) for p in inst.plans]
                r2 = M.ts_vcg(inst, bids=bids); o2 = M.true_outcome(inst, r2['win'], r2['X'], r2['Pi'])
                rows.append(dict(seed=s, side='carrier', kind='losing, proportional', gain=o2['u_c'][i] - fb['u_c'][i]))
        for o in rng.sample(unused_o, min(n_agents, len(unused_o))):
            for f in factors:
                R = {r: (v * f if inst.owner_of[r[0]] == o else v) for r, v in inst.theta.items()}
                r2 = M.ts_vcg(inst, reserves=R); o2 = M.true_outcome(inst, r2['win'], r2['X'], r2['Pi'])
                rows.append(dict(seed=s, side='owner', kind='unused, proportional', gain=o2['u_o'][o] - fb['u_o'][o]))
        for i in rng.sample(winners, min(n_agents, len(winners))):
            for _ in range(n_draws):
                bids = [p['value'] * (float(nrng.lognormal(0, 0.5)) if p['carrier'] == i else 1) for p in inst.plans]
                r2 = M.ts_vcg(inst, bids=bids); o2 = M.true_outcome(inst, r2['win'], r2['X'], r2['Pi'])
                rows.append(dict(seed=s, side='carrier', kind='winning, per-plan', gain=o2['u_c'][i] - fb['u_c'][i]))
        for o in rng.sample(used_o, min(n_agents, len(used_o))):
            for _ in range(n_draws):
                R = {r: (v * float(nrng.lognormal(0, 0.5)) if inst.owner_of[r[0]] == o else v) for r, v in inst.theta.items()}
                r2 = M.ts_vcg(inst, reserves=R); o2 = M.true_outcome(inst, r2['win'], r2['X'], r2['Pi'])
                rows.append(dict(seed=s, side='owner', kind='used, per-resource', gain=o2['u_o'][o] - fb['u_o'][o]))
        print('E4b', s, flush=True)
    _save('E4b_misreports_extended', rows)


def E5_sensitivity(seeds):
    rows = []
    grid = [('n_carriers', v) for v in (20, 40, 80)] + [('theta_scale', v) for v in (0.5, 1.0, 2.0)] + \
           [('gamma_scale', v) for v in (0.5, 1.0, 2.0)] + [('scenario', v) for v in ('free', 'moderate', 'congested')]
    for par, val in grid:
        for s in seeds:
            kw = dict(n_carriers=40, scenario='congested'); kw[par] = val
            sc = kw.pop('scenario'); n = kw.pop('n_carriers')
            inst = real_instance(s, sc, n, **kw)
            res = M.ts_vcg(inst); fb = M.true_outcome(inst, res['win'], res['X'], res['Pi']); W = fb['welfare']
            oc = _outcome(inst, da_clock(inst, B=0.0, **CLOCK_KW))
            rows.append(dict(param=par, value=val, seed=s, W_star=W, vcg_sub_rel=fb['subsidy'] / W if W > 0 else np.nan,
                             clock_eff=oc['welfare'] / W if W > 0 else np.nan, served=fb['n_served']))
        print('E5', par, val, flush=True)
    _save('E5_sensitivity', rows)


def E6_scaling(sizes=((6, 5, 50), (8, 6, 75), (10, 8, 100), (12, 9, 150), (14, 10, 200)), reps=2, clock_max=100):
    """Synthetic grids calibrated to the real network (blocks ~400x500 ft, 2 parcels per block)."""
    rows = []
    for nxb, nyb, n in sizes:
        for s in range(reps):
            inst = build_instance(synthetic_cbd(nxb, nyb, parcels_per_side=(1, 2), seed=s),
                                  Config(n_carriers=n, seed=50 + s, scenario='congested', horizon_slots=90))
            res = M.ts_vcg(inst)
            tc = np.nan
            if n <= clock_max:
                t = time.perf_counter(); da_clock(inst, B=0.0, **CLOCK_KW); tc = time.perf_counter() - t
            rows.append(dict(blocks=nxb * nyb, carriers=n, plans=len(inst.plans), resources=len(res['wdp'].res_index),
                             t_step1=res['t_step1'], t_vcg=res['t_total'], t_clock=tc, seed=s))
            print('E6', nxb * nyb, n, round(res['t_total'], 2), round(tc, 1), flush=True)
    _save('E6_scaling', rows)


def E7_collusion(seeds, factors=(0.0, 0.5, 0.8, 1.25, 1.5, 2.0)):
    """Joint misreports by two owners whose parcels lie on the same winning plan (complements).
    Factors < 1 are joint understatement, > 1 joint overstatement. Gains are in true utility."""
    rows = []
    for s in seeds:
        inst = real_instance(s, 'congested')
        res = M.ts_vcg(inst); fb = M.true_outcome(inst, res['win'], res['X'], res['Pi'])
        clk = da_clock(inst, B=0.0, **CLOCK_KW); oc = _outcome(inst, clk)
        pairs = set()
        for j in res['win']:
            ow = sorted({inst.owner_of[r[0]] for r in inst.plans[j]['use']})
            pairs |= {(a, b) for k, a in enumerate(ow) for b in ow[k + 1:]}
        for a, b in sorted(pairs)[:6]:
            for f in factors:
                R = {r: (v * f if inst.owner_of[r[0]] in (a, b) else v) for r, v in inst.theta.items()}
                r2 = M.ts_vcg(inst, reserves=R); o2 = M.true_outcome(inst, r2['win'], r2['X'], r2['Pi'])
                ga, gb = o2['u_o'][a] - fb['u_o'][a], o2['u_o'][b] - fb['u_o'][b]
                rows.append(dict(seed=s, mech='TS-VCG', factor=f, joint_gain=ga + gb, gain_a=ga, gain_b=gb,
                                 both_gain=bool(ga > 1e-9 and gb > 1e-9), subsidy_change=o2['subsidy'] - fb['subsidy'],
                                 welfare_change=o2['welfare'] - fb['welfare']))
                c2 = _outcome(inst, da_clock(inst, B=0.0, th_report={a: inst.theta_owner[a] * f, b: inst.theta_owner[b] * f},
                                             **CLOCK_KW))
                ga, gb = c2['u_o'][a] - oc['u_o'][a], c2['u_o'][b] - oc['u_o'][b]
                rows.append(dict(seed=s, mech='Clock (B=0)', factor=f, joint_gain=ga + gb, gain_a=ga, gain_b=gb,
                                 both_gain=bool(ga > 1e-9 and gb > 1e-9), subsidy_change=c2['subsidy'] - oc['subsidy'],
                                 welfare_change=c2['welfare'] - oc['welfare']))
        print('E7', s, flush=True)
    _save('E7_collusion', rows)


def E8_fragmentation_bound(seeds):
    """Proposition (ownership structure): compare the TS-VCG subsidy with the bound sum_j m_j beta_j <= m_max W*."""
    rows = []
    for sc in ['moderate', 'congested']:
        for s in seeds:
            inst = real_instance(s, sc)
            res = M.ts_vcg(inst); W = M.true_outcome(inst, res['win'], res['X'], res['Pi'])['welfare']
            ms, bound = [], 0.0
            for j in res['win']:
                p = inst.plans[int(j)]
                m = len({inst.owner_of[k] for (k, t) in p['use']}); ms.append(m)
                bound += m * (p['value'] - sum(inst.theta[r] * c for r, c in p['use'].items()))
            rows.append(dict(scenario=sc, seed=s, W_star=W, subsidy=float(res['subsidy']), owner_rents=float(sum(res['U_o'].values())),
                             bound=bound, m_mean=float(np.mean(ms)), m_max=int(max(ms)), n_exec=len(ms)))
        print('E8', sc, flush=True)
    _save('E8_fragmentation_bound', rows)


def E9_ownership(seeds):
    """Ownership structures (Proposition 2): same network, plans, and parcel costs; only ownership changes."""
    from . import fragmentation as F
    net = load_river_north(seed=0)
    tun = [real_instance(s, sc) for s in TUNING_SEEDS for sc in ['moderate', 'congested']]
    S = F.structures(net, tun)
    lab = {p.pid: p.label for p in net.parcels}
    rows = []
    for sc in ['moderate', 'congested']:
        Bh = historical_welfare(sc)
        for s in seeds:
            base = real_instance(s, sc)
            r0 = M.ts_vcg(base)
            for name, groups in S.items():
                inst = F.reown(base, groups)
                res = M.ts_vcg(inst); fb = M.true_outcome(inst, res['win'], res['X'], res['Pi']); W = fb['welfare']
                # exact decomposition of the change in subsidy into one term per merged group (Prop. 2b)
                dP = [res['U_o'].get(2000 + g, 0.0) - sum(r0['U_o'].get(base.owner_of[k], 0.0) for k in grp)
                      for g, grp in enumerate(groups)]
                c0 = _outcome(inst, da_clock(inst, B=0.0, **CLOCK_KW))
                cb = _outcome(inst, da_clock(inst, B=Bh, **CLOCK_KW))
                rows.append(dict(scenario=sc, seed=s, structure=name, n_owners=len(inst.owners), W_star=W,
                                 subsidy=float(res['subsidy']), sub_rel=float(res['subsidy']) / W if W > 0 else np.nan,
                                 rents=float(sum(res['U_o'].values())), carrier_U=float(sum(res['U_c'].values())),
                                 dP_groups=[float(x) for x in dP],
                                 clock0_eff=c0['welfare'] / W if W > 0 else np.nan, clock0_sub=c0['subsidy'],
                                 clockB_eff=cb['welfare'] / W if W > 0 else np.nan, clockB_sub=cb['subsidy']))
            print('E9', sc, s, flush=True)
    _save('E9_ownership', dict(structures={k: [[lab[x] for x in g] for g in v] for k, v in S.items()}, rows=rows))


def E10_substitutability(seeds):
    """Route substitutability and capacity: paths per request, plans per carrier, slot capacity (congested)."""
    grid = [('k_paths', v) for v in (1, 2, 4, 8)] + [('max_plans', v) for v in (4, 12, 24)] + [('capacity', v) for v in (1, 2, 3)]
    rows = []
    for par, val in grid:
        for s in seeds:
            inst = real_instance(s, 'congested', **{par: val})
            res = M.ts_vcg(inst); fb = M.true_outcome(inst, res['win'], res['X'], res['Pi']); W = fb['welfare']
            ms, bound = [], 0.0
            for j in res['win']:
                p = inst.plans[int(j)]
                m = len({inst.owner_of[k] for (k, t) in p['use']}); ms.append(m)
                bound += m * (p['value'] - sum(inst.theta[r] * c for r, c in p['use'].items()))
            c0 = _outcome(inst, da_clock(inst, B=0.0, **CLOCK_KW))
            rows.append(dict(param=par, value=val, seed=s, W_star=W, subsidy=float(res['subsidy']),
                             sub_rel=float(res['subsidy']) / W if W > 0 else np.nan, bound_rel=bound / W if W > 0 else np.nan,
                             m_mean=float(np.mean(ms)) if ms else np.nan, n_plans=len(inst.plans),
                             clock0_eff=c0['welfare'] / W if W > 0 else np.nan))
        print('E10', par, val, flush=True)
    _save('E10_substitutability', rows)


def E11_clock_params(seeds):
    """Sensitivity of TS-Clock (B=0) to its step sizes and starting offer, one at a time around CLOCK_KW."""
    grid = [('dp', v) for v in (0.015, 0.03, 0.06)] + [('p_mult', v) for v in (1.0, 1.02, 1.05)] + \
           [('dq', v) for v in (0.005, 0.01, 0.02)] + [('q0_z', v) for v in (1.645, 2.326, 3.09)]
    rows = []
    for sc in ['moderate', 'congested']:
        for s in seeds:
            inst = real_instance(s, sc)
            res = M.ts_vcg(inst); W = M.true_outcome(inst, res['win'], res['X'], res['Pi'])['welfare']
            for par, val in grid:
                kw = dict(CLOCK_KW); kw[par] = val
                c = da_clock(inst, B=0.0, **kw); o = _outcome(inst, c)
                rows.append(dict(scenario=sc, seed=s, param=par, value=val, eff=o['welfare'] / W, rounds=c['rounds'],
                                 subsidy=o['subsidy']))
            print('E11', sc, s, flush=True)
    _save('E11_clock_params', rows)


def E12_priority(seeds):
    """TS-Clock with alternative public priority rules in the tentative allocation."""
    rows = []
    for sc in ['moderate', 'congested']:
        Bh = historical_welfare(sc)
        for s in seeds:
            inst = real_instance(s, sc)
            res = M.ts_vcg(inst); W = M.true_outcome(inst, res['win'], res['X'], res['Pi'])['welfare']
            for pr in ['count', 'g', 'class']:
                for b, B in [(0, 0.0), (1, Bh)]:
                    c = da_clock(inst, B=B, priority=pr, **CLOCK_KW); o = _outcome(inst, c)
                    rows.append(dict(scenario=sc, seed=s, priority=pr, lam=b, eff=o['welfare'] / W, subsidy=o['subsidy'],
                                     served=o['n_served'], rounds=c['rounds']))
            print('E12', sc, s, flush=True)
    _save('E12_priority', rows)


def E13_congestion_components(seeds):
    """Separate the effects of link congestion and intersection holding on the value of private airspace."""
    rows = []
    for sc in ['free', 'link', 'holding', 'moderate', 'congested']:
        Bh = historical_welfare(sc)
        for s in seeds:
            inst = real_instance(s, sc)
            res = M.ts_vcg(inst); fb = M.true_outcome(inst, res['win'], res['X'], res['Pi']); W = fb['welfare']
            c0 = _outcome(inst, da_clock(inst, B=0.0, **CLOCK_KW))
            rows.append(dict(scenario=sc, seed=s, W_star=W, Wbar=Bh, sub_rel=float(res['subsidy']) / W if W > 0 else np.nan,
                             served=fb['n_served'], clock0_eff=c0['welfare'] / W if W > 0 else np.nan,
                             pub_time=float(np.mean([q['pub_time'] for q in inst.requests]))))
        print('E13', sc, flush=True)
    _save('E13_congestion_components', rows)


def E14_guard(seeds):
    """Separation buffer: one guard slot reserved after each occupancy of a parcel (no owner cost)."""
    rows = []
    for sc in ['moderate', 'congested']:
        for s in seeds:
            for gs in (0, 1):
                inst = real_instance(s, sc, guard_slots=gs)
                res = M.ts_vcg(inst); fb = M.true_outcome(inst, res['win'], res['X'], res['Pi']); W = fb['welfare']
                c0 = _outcome(inst, da_clock(inst, B=0.0, **CLOCK_KW))
                rows.append(dict(scenario=sc, seed=s, guard=gs, W_star=W, sub_rel=float(res['subsidy']) / W if W > 0 else np.nan,
                                 served=fb['n_served'], clock0_eff=c0['welfare'] / W if W > 0 else np.nan, n_plans=len(inst.plans)))
            print('E14', sc, s, flush=True)
    _save('E14_guard', rows)


def E15_holding(seeds, holds=(0, 5, 10, 15, 25, 40)):
    """Transparent scenario analysis of the intersection holding delay (heavy link load)."""
    from .instance import SCENARIOS
    rows = []
    for h in holds:
        name = f'hold{h}'; SCENARIOS[name] = dict(load=(0.7, 1.1), hold=float(h))
        for s in seeds:
            inst = real_instance(s, name)
            res = M.ts_vcg(inst); fb = M.true_outcome(inst, res['win'], res['X'], res['Pi']); W = fb['welfare']
            c0 = _outcome(inst, da_clock(inst, B=0.0, **CLOCK_KW))
            rows.append(dict(hold=h, seed=s, W_star=W, sub_rel=float(res['subsidy']) / W if W > 0 else np.nan,
                             clock0_eff=c0['welfare'] / W if W > 0 else np.nan, served=fb['n_served']))
        print('E15', h, flush=True)
    _save('E15_holding', rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--only', nargs='*')
    a = ap.parse_args()
    seeds = range(3) if a.quick else range(50)      # main comparison (E2), budget trade-off (E3), bound (E8)
    exps = dict(E1=lambda: E1_worked_example(), E2=lambda: E2_benchmarks(seeds), E3=lambda: E3_frontier(seeds),
                E4=lambda: E4_misreports(range(2) if a.quick else range(5)), E5=lambda: E5_sensitivity(range(2) if a.quick else range(10)),
                E7=lambda: E7_collusion(range(2) if a.quick else range(5)), E8=lambda: E8_fragmentation_bound(seeds), E15=lambda: E15_holding(range(2) if a.quick else range(20)), E12=lambda: E12_priority(range(2) if a.quick else range(50)), E13=lambda: E13_congestion_components(range(2) if a.quick else range(20)), E14=lambda: E14_guard(range(2) if a.quick else range(20)), E11=lambda: E11_clock_params(range(2) if a.quick else range(20)), E9=lambda: E9_ownership(range(2) if a.quick else range(20)), E10=lambda: E10_substitutability(range(2) if a.quick else range(20)), E4b=lambda: E4b_misreports_extended(range(2) if a.quick else range(5)), E6=lambda: E6_scaling(reps=1 if a.quick else 2))
    for k, f in exps.items():
        if a.only and k not in a.only: continue
        t = time.perf_counter(); f(); print(k, 'done in %.0fs' % (time.perf_counter() - t), flush=True)


if __name__ == '__main__':
    main()
