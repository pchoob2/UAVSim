"""Draw all paper figures from results/*.json into figures/ (PDF + PNG preview).

    python -m uavsim.make_figures
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from . import figstyle as FS
from .network import load_river_north
from .figures import network_map

HERE = os.path.dirname(__file__)
RES, FIG = os.path.join(HERE, 'results'), os.path.join(HERE, 'figures')


def _load(name):
    p = os.path.join(RES, name + '.json')
    return json.load(open(p)) if os.path.exists(p) else None


def _save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, name + '.pdf')); fig.savefig(os.path.join(FIG, name + '.png'), dpi=160)
    plt.close(fig)


def fig_network():
    fig, _ = network_map(load_river_north(seed=0))
    _save(fig, 'fig_network')


def fig_worked_routes():
    d = _load('E1_worked_example')
    if not d: return
    net = load_river_north(seed=0)
    FS.apply()
    fig, axes = plt.subplots(2, 1, figsize=(FS.TEXTWIDTH_IN, FS.TEXTWIDTH_IN * 1.3))
    for ax, key, ttl in [(axes[0], 'win_vcg', '(a) TS-VCG (efficient allocation)'),
                         (axes[1], 'win_clock', '(b) TS-Clock with $B=0$')]:
        routes = [(f"Carrier {p['carrier']}", p['path_nodes'], FS.PALETTE['ABCDEF'.index(p['carrier'])])
                  for p in d['plans'] if p[key]]
        network_map(net, routes=routes, ax=ax, scalebar=(key == 'win_clock'))
        ax.set_title(ttl, loc='left')
    fig.tight_layout()
    _save(fig, 'fig_worked_routes')


NAMES = {'Clock (B=Wbar)': r'TS-Clock ($B=\bar W$)', 'Clock (B=0)': 'TS-Clock ($B=0$)', 'Stable min-subsidy': 'Stable min. subsidy',
         'Posted price': 'Posted price (calibrated)', 'FCFS': 'FCFS at reports'}


def fig_benchmarks():
    rows = _load('E2_benchmarks')
    if not rows: return
    FS.apply()
    order = ['TS-VCG', 'Clock (B=Wbar)', 'Clock (B=0)', 'One-sided VCG', 'Stable min-subsidy', 'Pay-as-bid',
             'FCFS', 'Posted price', 'Posted price (oracle)', 'Public only']
    order = [m for m in order if any(r['mech'] == m for r in rows)]
    fig, axes = plt.subplots(1, 2, figsize=(FS.TEXTWIDTH_IN, 3.0), sharey=True)
    y = np.arange(len(order))[::-1]
    for ax, (key, lab) in zip(axes, [('eff', 'Welfare (share of first-best)'), ('sub_rel', 'Platform subsidy / first-best welfare')]):
        for k, (sc, dy) in enumerate([('moderate', 0.18), ('congested', -0.18)]):
            vals = [[r[key] for r in rows if r['mech'] == m and r['scenario'] == sc] for m in order]
            m_ = np.array([np.mean(v) for v in vals]); lo = np.array([np.min(v) for v in vals]); hi = np.array([np.max(v) for v in vals])
            ax.barh(y + dy, m_, height=0.34, color=FS.PALETTE[k], label=f'{sc.capitalize()} corridors')
            ax.errorbar(m_, y + dy, xerr=[m_ - lo, hi - m_], fmt='none', ecolor=FS.TEXT, elinewidth=0.6, capsize=1.5)
        ax.axvline(0, color=FS.MUTED, lw=0.8); ax.set_xlabel(lab); ax.grid(axis='y', visible=False)
    axes[0].set_yticks(y); axes[0].set_yticklabels([NAMES.get(m, m) for m in order])
    fig.legend(*axes[0].get_legend_handles_labels(), loc='upper center', ncol=2, bbox_to_anchor=(0.55, 1.05))
    _save(fig, 'fig_benchmarks')


def fig_frontier():
    rows = _load('E3_frontier')
    if not rows: return
    FS.apply()
    fig, ax = plt.subplots(figsize=(FS.TEXTWIDTH_IN * 0.62, 2.8))
    for k, sc in enumerate(['moderate', 'congested']):
        Bs = sorted({r['B'] for r in rows if r['mech'] == 'Clock'})
        E = np.array([[r['eff'] for r in rows if r['mech'] == 'Clock' and r['scenario'] == sc and r['B'] == b] for b in Bs])
        ax.plot(Bs, E.mean(1), marker='o', color=FS.PALETTE[k], label=f'Clock auction, {sc} corridors')
        ax.fill_between(Bs, np.percentile(E, 25, axis=1), np.percentile(E, 75, axis=1), color=FS.PALETTE[k], alpha=0.12, lw=0)
        v = np.mean([r['subsidy'] / r['Wbar'] for r in rows if r['mech'] == 'TS-VCG' and r['scenario'] == sc])
        ax.plot([v], [1.0], marker='*', ms=10, color=FS.PALETTE[k], ls='none')
        if k == 1:
            ax.annotate('TS-VCG (first-best)', (v, 1.0), xytext=(-10, -14), textcoords='offset points', ha='right', fontsize=7.5)
        e2 = _load('E2_benchmarks')
        if e2:
            pp = np.mean([r['eff'] for r in e2 if r['mech'] == 'Posted price' and r['scenario'] == sc])
            ax.axhline(pp, color=FS.PALETTE[k], ls='--', lw=1.0)
            ax.annotate(f'calibrated posted price ({sc})', (max(Bs) + 0.15, pp), xytext=(0, 3 if k == 1 else -9),
                        textcoords='offset points', ha='left', fontsize=7, color=FS.MUTED)
    ax.set_xlabel(r'Subsidy budget $B$ / historical mean welfare $\bar W$'); ax.set_ylabel('Welfare (share of first-best)')
    ax.set_ylim(0, 1.08); ax.legend(loc='lower right')
    _save(fig, 'fig_frontier')


LBL = {'Clock (B=0)': 'Clock\n(B=0)', 'Clock (B=Wbar)': 'Clock\n($B=\\bar W$)', 'One-sided VCG': 'One-sided\nVCG', 'Pay-as-bid': 'Pay-as-\nbid'}


def fig_misreports():
    rows = _load('E4_misreports')
    if not rows: return
    FS.apply()
    fig, axes = plt.subplots(1, 2, figsize=(FS.TEXTWIDTH_IN, 2.5), sharey=True)
    for ax, side, mechs in [(axes[0], 'carrier', ['TS-VCG', 'Clock (B=0)', 'Clock (B=Wbar)', 'Pay-as-bid']),
                            (axes[1], 'owner', ['TS-VCG', 'Clock (B=0)', 'Clock (B=Wbar)', 'One-sided VCG'])]:
        for k, m in enumerate(mechs):
            g = [r['gain'] for r in rows if r['side'] == side and r['mech'] == m]
            x = k + np.random.default_rng(k).uniform(-0.15, 0.15, len(g))
            ax.plot(x, g, 'o', ms=3.5, color=FS.PALETTE[k], alpha=0.8)
        ax.axhline(0, color=FS.MUTED, lw=0.8)
        ax.set_xticks(range(len(mechs))); ax.set_xticklabels([LBL.get(m, m) for m in mechs], fontsize=7); ax.grid(axis='x', visible=False)
        ax.set_title(f'{side.capitalize()} misreports')
    axes[0].set_ylabel('Utility gain from misreporting ($)')
    _save(fig, 'fig_misreports')


def fig_sensitivity():
    rows = _load('E5_sensitivity')
    if not rows: return
    FS.apply()
    pars = [('n_carriers', 'Carriers'), ('theta_scale', 'Owner cost (×)'),
            ('gamma_scale', 'Value of time (×)'), ('scenario', 'Corridor congestion')]
    short = {'free': 'free', 'moderate': 'mod.', 'congested': 'cong.'}
    fig, axes = plt.subplots(2, 4, figsize=(FS.TEXTWIDTH_IN, 3.9))
    for c, (p, lab) in enumerate(pars):
        vals = []
        for r in rows:
            if r['param'] == p and r['value'] not in vals: vals.append(r['value'])
        for rr, (key, ylab) in enumerate([('clock_eff', 'Clock welfare\n(share of first-best)'), ('W_star', 'First-best welfare ($)')]):
            ax = axes[rr, c]
            m = [np.mean([r[key] for r in rows if r['param'] == p and r['value'] == v]) for v in vals]
            ax.plot(range(len(vals)), m, marker='o', color=FS.PALETTE[0])
            ax.set_xticks(range(len(vals))); ax.set_xticklabels([short.get(v, str(v)) for v in vals])
            if c == 0: ax.set_ylabel(ylab)
            if rr == 1: ax.set_xlabel(lab)
            if rr == 0: ax.set_ylim(0, 1)
    fig.tight_layout(w_pad=0.6)
    _save(fig, 'fig_sensitivity')


def fig_scaling():
    rows = _load('E6_scaling')
    if not rows: return
    FS.apply()
    fig, ax = plt.subplots(figsize=(FS.TEXTWIDTH_IN * 0.55, 2.6))
    for k, (key, lab) in enumerate([('t_step1', 'TS-VCG step 1'), ('t_vcg', 'TS-VCG (all steps)'), ('t_clock', 'Clock auction')]):
        x = [r['plans'] for r in rows]; y = [r[key] for r in rows]
        o = np.argsort(x); ax.plot(np.array(x)[o], np.array(y)[o], marker='o', color=FS.PALETTE[k], label=lab)
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlabel('Number of submitted plans'); ax.set_ylabel('Runtime (s)')
    ax.legend()
    _save(fig, 'fig_scaling')


def _ci(x):
    x = np.asarray([v for v in x if v == v], float)
    return x.mean(), 1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0


STRUCT_SHORT = {'Individual (30 owners)': 'Indi-\nvidual', 'Same-route pairs': 'Same-\nroute',
                'Alternative-route pairs': 'Alt.-\nroute', 'Block associations': 'Blocks\n',
                'Single owner': 'Single\n'}


def fig_ownership():
    d = _load('E9_ownership')
    if not d: return
    rows = d['rows']; FS.apply()
    names = list(d['structures'])
    fig, axes = plt.subplots(1, 2, figsize=(FS.TEXTWIDTH_IN, 2.9))
    x = np.arange(len(names))
    for ax, key, lab in [(axes[0], 'sub_rel', 'Subsidy / first-best welfare'),
                         (axes[1], 'clock0_eff', 'Share of first-best welfare')]:
        for k, (sc, dx) in enumerate([('moderate', -0.18), ('congested', 0.18)]):
            st = [_ci([r[key] for r in rows if r['scenario'] == sc and r['structure'] == n]) for n in names]
            ax.bar(x + dx, [m for m, _ in st], width=0.34, color=FS.PALETTE[k], label=f'{sc.capitalize()} corridors')
            ax.errorbar(x + dx, [m for m, _ in st], yerr=[h for _, h in st], fmt='none', ecolor=FS.TEXT, elinewidth=0.6, capsize=1.5)
        nown = [next(r['n_owners'] for r in rows if r['structure'] == n) for n in names]
        ax.set_xticks(x); ax.set_xticklabels([f"{STRUCT_SHORT.get(n, n)}\n({o})" for n, o in zip(names, nown)], fontsize=7.5)
        ax.set_ylabel(lab); ax.grid(axis='x', visible=False)
    axes[0].set_title('(a) TS-VCG subsidy', loc='left')
    axes[1].set_title('(b) TS-Clock welfare ($B=0$)', loc='left'); axes[1].set_ylim(0, 1)
    fig.legend(*axes[0].get_legend_handles_labels(), loc='upper center', ncol=2, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout()
    _save(fig, 'fig_ownership')


def fig_substitutability():
    rows = _load('E10_substitutability')
    if not rows: return
    FS.apply()
    pars = [('k_paths', 'Private paths per request'), ('max_plans', 'Plans per carrier (cap)'), ('capacity', 'UAVs per parcel and slot')]
    fig, axes = plt.subplots(1, 3, figsize=(FS.TEXTWIDTH_IN, 2.3), sharey=True)
    for ax, (par, lab) in zip(axes, pars):
        vals = sorted({r['value'] for r in rows if r['param'] == par})
        for k, (key, name, ls) in enumerate([('bound_rel', 'Bound (Prop. 2a)', '--'), ('sub_rel', 'TS-VCG subsidy', '-')]):
            st = [_ci([r[key] for r in rows if r['param'] == par and r['value'] == v]) for v in vals]
            m = np.array([a for a, _ in st]); h = np.array([b for _, b in st])
            ax.plot(range(len(vals)), m, ls=ls, marker='o', color=FS.PALETTE[k], label=name)
            ax.fill_between(range(len(vals)), m - h, m + h, color=FS.PALETTE[k], alpha=0.12, lw=0)
        ax.set_xticks(range(len(vals))); ax.set_xticklabels([str(v) for v in vals]); ax.set_xlabel(lab)
    axes[0].set_ylabel('Multiple of first-best welfare'); axes[0].set_ylim(3, 8.8)
    fig.legend(*axes[0].get_legend_handles_labels(), loc='upper center', ncol=2, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout()
    _save(fig, 'fig_substitutability')


def fig_holding():
    rows = _load('E15_holding')
    if not rows: return
    FS.apply()
    hs = sorted({r['hold'] for r in rows})
    fig, axes = plt.subplots(1, 3, figsize=(FS.TEXTWIDTH_IN, 2.3))
    specs = [('W_star', 'Dollars per window', '(a) First-best welfare', None),
             ('sub_rel', 'Multiple of first-best welfare', '(b) TS-VCG subsidy', None),
             ('clock0_eff', 'Share of first-best welfare', '(c) TS-Clock welfare ($B=0$)', (0, 1))]
    for k, (ax, (key, ylab, ttl, lim)) in enumerate(zip(axes, specs)):
        st = [_ci([r[key] for r in rows if r['hold'] == h]) for h in hs]
        m = np.array([a for a, _ in st]); e = np.array([b for _, b in st])
        ax.plot(hs, m, marker='o', color=FS.PALETTE[k]); ax.fill_between(hs, m - e, m + e, color=FS.PALETTE[k], alpha=0.12, lw=0)
        ax.set_title(ttl, loc='left'); ax.set_ylabel(ylab); ax.set_xticks([0, 10, 25, 40])
        if lim: ax.set_ylim(*lim)
    axes[1].set_xlabel('Holding delay per aerial intersection (s)')
    fig.tight_layout()
    _save(fig, 'fig_holding')


def main():
    for f in [fig_network, fig_worked_routes, fig_benchmarks, fig_frontier, fig_misreports, fig_sensitivity, fig_scaling,
              fig_ownership, fig_substitutability, fig_holding]:
        f(); print('drew', f.__name__)


if __name__ == '__main__':
    main()
