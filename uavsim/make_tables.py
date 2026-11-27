"""LaTeX tables for Section 4 from results/*.json -> tables/*.tex"""
import json, os
import numpy as np
HERE = os.path.dirname(__file__); RES = os.path.join(HERE, 'results'); TAB = os.path.join(HERE, 'tables')
L = lambda n: json.load(open(os.path.join(RES, n + '.json')))
CLASS = {'medical': 'Medical', 'food': 'Food', 'parcel': 'Parcel'}


def worked():
    d = L('E1_worked_example'); C = d['carriers']
    out = [r'\begin{table}[!htbp]', r'\centering', r'\footnotesize', r'\setlength{\tabcolsep}{3pt}',
           r"\caption{Route plans of the worked example (congested corridors). Times are flight times; ``Public'' is the best public-only route. Values and net values (value minus the owners' true costs) are in \$.}",
           r'\label{UAV tab: worked plans}',
           r'\begin{tabular}{llr>{\raggedright\arraybackslash}p{4.6cm}rrrrcc}', r'\toprule',
           r' & & $w_i$ & & \multicolumn{2}{c}{Time (min)} & & Net & TS- & TS- \\',
           r'\cmidrule(lr){5-6}',
           r'Carrier & Class & (\$/min) & Plan (parcels crossed) & Private & Public & Value & value & VCG & Clock \\', r'\midrule']
    last = None
    for p in d['plans']:
        c = p['carrier']; first = c != last; last = c
        out.append(' & '.join([c if first else '', CLASS[C[c]['type']] if first else '', f"{C[c]['w']:.2f}" if first else '',
                               r'\,$\to$\allowbreak\,'.join(p['parcels']), f"{p['time_min']:.2f}", f"{p['public_time_min']:.2f}" if first else '',
                               f"{p['value']:.2f}", f"{p['net_value']:.2f}", r'\checkmark' if p['win_vcg'] else '',
                               r'\checkmark' if p['win_clock'] else '']) + r' \\')
        if p is not d['plans'][-1] and d['plans'][d['plans'].index(p) + 1]['carrier'] != c: out.append(r'\addlinespace[2pt]')
    out += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
    return '\n'.join(out)


def worked_outcome():
    d = L('E1_worked_example'); C = d['carriers']; O = d['owners']
    rows = [r'\begin{table}[!htbp]', r'\centering', r'\footnotesize',
            r'\caption{Outcomes of the worked example (\$): payments $X_i$ and utilities $u_i$ of carriers; true costs per occupancy unit $\theta_o$ and payments $\Pi_o$ of owners that receive a payment under TS-VCG or TS-Clock ($B=0$). Under TS-Clock, an owner receives the final common offer for each occupancy unit it hosts; P8 receives twice the offer because the crossing of P8 spans a slot boundary and occupies two slots. Owners paid under only one mechanism, such as P12 and P13, lie on routes executed only under that mechanism (Figure~\ref{UAV fig: worked routes}).}',
            r'\label{UAV tab: worked outcome}', r'\begin{tabular}{lrrr@{\hspace{18pt}}lrrr}', r'\toprule',
            r'\multicolumn{4}{c}{Carriers} & \multicolumn{4}{c}{Owners} \\', r'\cmidrule(r{12pt}){1-4}\cmidrule{5-8}',
            r'Carrier & $X_i^{\mathrm{VCG}}$ & $u_i^{\mathrm{VCG}}$ & $X_i^{\mathrm{Clock}}$ & Parcel & $\theta_o$ & $\Pi_o^{\mathrm{VCG}}$ & $\Pi_o^{\mathrm{Clock}}$ \\', r'\midrule']
    car = [(k, v) for k, v in C.items()]
    own = sorted([(k, v) for k, v in O.items() if v['Pi_vcg'] > 1e-9 or v['Pi_clock'] > 1e-9], key=lambda z: int(z[0][1:]))
    for k in range(max(len(car), len(own))):
        a = car[k] if k < len(car) else None; b = own[k] if k < len(own) else None
        left = f"{a[0]} & {a[1]['X_vcg']:.2f} & {a[1]['U_vcg']:.2f} & {a[1]['X_clock']:.2f}" if a else ' & & &'
        right = f"{b[0]} & {b[1]['theta']:.2f} & {b[1]['Pi_vcg']:.2f} & {b[1]['Pi_clock']:.2f}" if b else ' & & &'
        rows.append(left + ' & ' + right + r' \\')
    v, c = d['vcg'], d['clock']
    rows += [r'\midrule',
             rf"\multicolumn{{8}}{{l}}{{Welfare: TS-VCG {v['welfare']:.2f}; TS-Clock {c['welfare']:.2f} ({100 * c['eff']:.0f}\% of first-best).}} \\",
             rf"\multicolumn{{8}}{{l}}{{Subsidy: TS-VCG {v['subsidy']:.2f}; TS-Clock {c['subsidy']:.2f}. Carriers served: {v['served']} and {c['served']}.}} \\",
             r'\bottomrule', r'\end{tabular}', r'\end{table}']
    return '\n'.join(rows)


def benchmarks():
    rows = L('E2_benchmarks')
    order = ['TS-VCG', 'Clock (B=Wbar)', 'Clock (B=0)', 'Posted price', 'Posted price (oracle)', 'FCFS', 'Pay-as-bid',
             'One-sided VCG', 'Stable min-subsidy', 'Public only']
    name = {'Clock (B=Wbar)': r'TS-Clock, $B=\bar W$', 'Clock (B=0)': r'TS-Clock, $B=0$', 'Posted price': 'Posted price (calibrated)',
            'Posted price (oracle)': r'Posted price (oracle)$^\dagger$', 'FCFS': 'FCFS at reports',
            'One-sided VCG': 'One-sided VCG', 'Stable min-subsidy': r'Stable min.\ subsidy'}
    ic = {'TS-VCG': 'Both', 'Clock (B=Wbar)': 'Both', 'Clock (B=0)': 'Both', 'Posted price': 'Both', 'Posted price (oracle)': '--',
          'FCFS': 'Carriers', 'Pay-as-bid': 'Neither', 'One-sided VCG': 'Carriers', 'Stable min-subsidy': 'Carriers', 'Public only': '--'}
    import json as _j
    from .run_experiments import TUNING_SEEDS  # noqa
    wb = _j.load(open(os.path.join(os.path.dirname(__file__), 'results', 'E3_frontier.json')))
    wbar = {sc: next(r['Wbar'] for r in wb if r['mech'] == 'TS-VCG' and r['scenario'] == sc) for sc in ['moderate', 'congested']}
    out = [r'\begin{table}[!htbp]', r'\centering', r'\footnotesize', r'\setlength{\tabcolsep}{3pt}',
           (r'\caption{Mechanism comparison on the River North network (40 carriers; %(n)d instances per scenario). Welfare is the mean share of first-best welfare $W^*$ within the candidate plan set, with 95\%% confidence half-widths in parentheses (Figure~\ref{UAV fig: benchmarks} shows the range); subsidy is the mean of per-instance subsidy$/W^*$ (negative values are platform surplus); surpluses are mean \$ per planning window. TS-Clock budgets are fixed in dollars before the auction; $\bar W$ is the mean first-best welfare on the tuning instances (\$%(wm).1f moderate, \$%(wc).1f congested). $^\dagger$Price chosen per instance with knowledge of all costs; not implementable.}' % dict(wm=wbar['moderate'], wc=wbar['congested'], n=len({r['seed'] for r in rows}))),
           r'\label{UAV tab: benchmarks}', r'\begin{tabular}{llrrrrrrrr}', r'\toprule',
           r' & & \multicolumn{4}{c}{Moderate corridors} & \multicolumn{4}{c}{Congested corridors} \\',
           r'\cmidrule(lr){3-6}\cmidrule(l){7-10}',
           r' & Truthful & & & \multicolumn{2}{c}{Surplus} & & & \multicolumn{2}{c}{Surplus} \\', r'Mechanism & for & Welfare & Subsidy & Carrier & Owner & Welfare & Subsidy & Carrier & Owner \\', r'\midrule']
    for m in order:
        cells = [name.get(m, m), ic[m]]
        for sc in ['moderate', 'congested']:
            rs = [r for r in rows if r['mech'] == m and r['scenario'] == sc]
            e = [r['eff'] for r in rs]; me, he = _ci(e)
            cells += [(f"{me:.2f}" + r"\,{\scriptsize(" + f"{he:.2f}".lstrip('0') + ")}") if m != 'TS-VCG' and m not in ('Pay-as-bid', 'One-sided VCG', 'Stable min-subsidy', 'Public only') else f"{me:.2f}",
                      f"{np.mean([r['sub_rel'] for r in rs]):.2f}", f"{np.mean([r['cs'] for r in rs]):.1f}",
                      f"{np.mean([r['os'] for r in rs]):.1f}"]
        out.append(' & '.join(cells).replace('-0.00', '0.00') + r' \\')
    meta = [r for r in rows if r['mech'] == '_meta']
    W = {sc: np.mean([r['W_star'] for r in meta if r['scenario'] == sc]) for sc in ['moderate', 'congested']}
    out += [r'\midrule', rf"\multicolumn{{10}}{{l}}{{Mean first-best welfare $W^*$: \${W['moderate']:.1f} (moderate), \${W['congested']:.1f} (congested).}} \\",
            r'\bottomrule', r'\end{tabular}', r'\end{table}']
    return '\n'.join(out)



def _ci(x):
    x = np.asarray([v for v in x if v == v], float)
    return x.mean(), (1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0)


MCF = (0.0, 0.1, 0.2, 0.3, 0.5)


def public_funds():
    """Welfare net of the excess cost of public funds, lambda_f * max(P, 0), as a share of first-best welfare."""
    e3 = L('E3_frontier'); e2 = L('E2_benchmarks')
    n = len({r['seed'] for r in e3})
    specs = [('TS-VCG', lambda sc: [r for r in e3 if r['mech'] == 'TS-VCG' and r['scenario'] == sc])]
    for b in (0, 0.5, 1, 2):
        specs.append((rf'TS-Clock, $B={b:g}\bar W$' if b not in (0, 1) else (r'TS-Clock, $B=0$' if b == 0 else r'TS-Clock, $B=\bar W$'),
                      (lambda bb: (lambda sc: [r for r in e3 if r['mech'] == 'Clock' and r['B'] == bb and r['scenario'] == sc]))(b)))
    specs.append(('Posted price (calibrated)', lambda sc: [r for r in e2 if r['mech'] == 'Posted price' and r['scenario'] == sc]))
    out = [r'\begin{table}[!htbp]', r'\centering', r'\footnotesize',
           rf'\caption{{Welfare net of the excess cost of public funds, $W-\lambda_f\max\{{P,0\}}$, as a share of first-best welfare (means over {n} instances per scenario, computed instance by instance). $\lambda_f$ is the marginal cost of public funds minus one.}}',
           r'\label{UAV tab: public funds}', r'\begin{tabular}{l' + 'r' * (2 * len(MCF)) + '}', r'\toprule',
           rf' & \multicolumn{{{len(MCF)}}}{{c}}{{Moderate corridors}} & \multicolumn{{{len(MCF)}}}{{c}}{{Congested corridors}} \\',
           rf'\cmidrule(lr){{2-{1 + len(MCF)}}}\cmidrule(l){{{2 + len(MCF)}-{1 + 2 * len(MCF)}}}',
           r'$\lambda_f$ & ' + ' & '.join([f'{l:g}' for l in MCF] * 2) + r' \\', r'\midrule']
    Wst = {(r['scenario'], r['seed']): r['welfare'] for r in e3 if r['mech'] == 'TS-VCG'}
    best = {}
    for name, sel in specs:
        cells = [name]
        for sc in ['moderate', 'congested']:
            rs = sel(sc)
            for l in MCF:
                v = np.mean([(r['welfare'] - l * max(r['subsidy'], 0.0)) / Wst[(sc, r['seed'])] for r in rs])
                cells.append(f'{v:.2f}'.replace('-0.00', '0.00'))
                best[(sc, l)] = max(best.get((sc, l), (-9, '')), (v, name))
        out.append(' & '.join(cells) + r' \\')
    out += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
    return '\n'.join(out)


def clock_params():
    rows = L('E11_clock_params')
    if not rows: return ''
    lab = {'dp': r'Carrier step $\delta$ (\$/min)', 'p_mult': r'Deficit multiplier $1+\rho$', 'dq': r'Offer reduction $\varepsilon$',
           'q0_z': r'Starting offer $q^0$ (quantile of prior)'}
    qn = {1.645: '95th pct.', 2.326: '99th pct.', 3.09: '99.9th pct.'}
    base = {'dp': 0.03, 'p_mult': 1.02, 'dq': 0.01, 'q0_z': 2.326}
    n = len({r['seed'] for r in rows})
    out = [r'\begin{table}[!htbp]', r'\centering', r'\footnotesize',
           rf'\caption{{Sensitivity of TS-Clock ($B=0$) to its step sizes and starting offer, varied one at a time around the tuned values (marked *); welfare as a share of first-best, with 95\% confidence half-widths, and mean number of rounds ({n} instances per scenario).}}',
           r'\label{UAV tab: clock params}', r'\begin{tabular}{llrrrr}', r'\toprule',
           r' & & \multicolumn{2}{c}{Moderate} & \multicolumn{2}{c}{Congested} \\', r'\cmidrule(lr){3-4}\cmidrule(l){5-6}',
           r'Parameter & Value & Welfare & Rounds & Welfare & Rounds \\', r'\midrule']
    for par in ['dp', 'p_mult', 'dq', 'q0_z']:
        vals = sorted({r['value'] for r in rows if r['param'] == par})
        for k, v in enumerate(vals):
            cells = [lab[par] if k == 0 else '', (qn.get(v, f'{v:g}') if par == 'q0_z' else f'{v:g}') + ('*' if abs(v - base[par]) < 1e-9 else '')]
            for sc in ['moderate', 'congested']:
                rs = [r for r in rows if r['param'] == par and r['value'] == v and r['scenario'] == sc]
                m, h = _ci([r['eff'] for r in rs])
                cells += [f'{m:.2f} $\\pm$ {h:.2f}', f"{np.mean([r['rounds'] for r in rs]):.0f}"]
            out.append(' & '.join(cells) + r' \\')
        if par != 'q0_z': out.append(r'\addlinespace[2pt]')
    out += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
    return '\n'.join(out)

def main():
    os.makedirs(TAB, exist_ok=True)
    for n, f in [('tab_worked_plans', worked), ('tab_worked_outcome', worked_outcome), ('tab_benchmarks', benchmarks),
                 ('tab_public_funds', public_funds), ('tab_clock_params', clock_params)]:
        open(os.path.join(TAB, n + '.tex'), 'w').write(f()); print('wrote', n)


if __name__ == '__main__':
    main()
