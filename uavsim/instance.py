"""Build an auction instance: congestion on public corridors, delivery requests,
route options (k-shortest paths x departure slots), time-expanded resource use,
carrier plan values (XOR), and owner per-flight costs."""
from dataclasses import dataclass, field
import itertools
import math
import random
import networkx as nx
import numpy as np

SCENARIOS = {   # public-corridor congestion: (load ratio range f/kappa, holding delay at aerial intersections [s])
    'free':      dict(load=(0.0, 0.0), hold=0.0),
    'moderate':  dict(load=(0.4, 0.8), hold=10.0),
    'congested': dict(load=(0.7, 1.1), hold=25.0),
    'link':      dict(load=(0.7, 1.1), hold=0.0),     # heavy link congestion only (no intersection holding)
    'holding':   dict(load=(0.0, 0.0), hold=25.0),    # heavy intersection holding only (free-flowing links)
}
REQUEST_TYPES = {  # cost of time [$/min], share, deadline slack factor on public time
    'medical':  dict(gamma=(2.0, 4.0), share=0.15, slack=(0.8, 1.1)),
    'food':     dict(gamma=(0.5, 1.5), share=0.45, slack=(0.9, 1.3)),
    'parcel':   dict(gamma=(0.1, 0.5), share=0.40, slack=(1.0, 1.6)),
}


@dataclass
class Config:
    speed: float = 35.0              # ft/s
    slot: float = 30.0               # s, slot length Delta
    horizon_slots: int = 60          # 30-min planning window
    capacity: int = 1                # c_kt
    alpha: float = 0.15; beta: float = 4.0
    scenario: str = 'congested'
    n_carriers: int = 20
    req_per_carrier: tuple = (1, 3)
    k_paths: int = 4
    dep_offsets: tuple = (0, 1, 2)   # departure delays in slots
    max_plans: int = 12
    energy_per_ft: float = 0.0047 / 5280.0   # $/ft (Dorling et al. 2017; EIA 2024)
    lateness_mult: float = 5.0       # lateness penalty = mult * gamma per minute late
    theta_mean: dict = field(default_factory=lambda: {'commercial': 0.15, 'residential': 0.40})  # $/flight
    theta_sigma: float = 0.5         # lognormal dispersion
    theta_scale: float = 1.0         # sensitivity multiplier on owner costs
    gamma_scale: float = 1.0         # sensitivity multiplier on carrier time costs
    single_param: bool = True        # one private number per carrier (w_i) and per owner (theta_o)
    guard_slots: int = 0             # slots reserved on a parcel after each occupancy (separation buffer; no owner cost)
    seed: int = 0


@dataclass
class Instance:
    cfg: Config
    plans: list          # list of dict(carrier, value, use={(k,t):count}, routes=[...])
    carriers: list
    theta: dict          # (k,t) -> true per-flight cost
    owner_of: dict       # parcel -> owner
    owners: dict         # owner -> parcels
    requests: list
    net: object = None


def cap_use(p):
    """Capacity footprint of a plan: occupied resources plus reserved guard slots (guards carry no owner cost)."""
    g = p.get('guard')
    if not g: return p['use']
    out = dict(p['use'])
    for r, c in g.items(): out[r] = out.get(r, 0) + c
    return out


def _edge_time(G, u, v, cfg, load):
    d = G[u][v]
    ff = d['length'] / cfg.speed
    if d['kind'] == 'public':
        t = ff * (1 + cfg.alpha * load[(u, v)] ** cfg.beta)
    else:
        t = ff
    if G.nodes[v]['kind'] == 'intersection':
        t += SCENARIOS[cfg.scenario]['hold']
    return t


def build_instance(net, cfg: Config, fixed=None):
    """fixed: optional list of dict(carrier, o, d, type[, release]) with node labels or ids,
    used for the worked example (carriers A-F of the paper)."""
    rng = random.Random(cfg.seed); nrng = np.random.default_rng(cfg.seed)
    G = net.G
    lo, hi = SCENARIOS[cfg.scenario]['load']
    load = {(u, v): (rng.uniform(lo, hi) if d['kind'] == 'public' else 0.0) for u, v, d in G.edges(data=True)}
    load.update({(v, u): load[(u, v)] for u, v in list(load) if G[u][v]['kind'] == 'public'})  # symmetric
    for u, v in G.edges():
        G[u][v]['time'] = _edge_time(G, u, v, cfg, load)
    Gpub = G.edge_subgraph([(u, v) for u, v, d in G.edges(data=True) if d['kind'] == 'public']).copy()

    owner_of = {p.pid: p.owner for p in net.parcels}
    kind_of = {p.pid: p.kind for p in net.parcels}
    theta, theta_owner, phi = {}, {}, {}
    if cfg.single_param:
        for o, pids in net.owners.items():
            kind = kind_of[pids[0]]; mu = cfg.theta_mean[kind] * cfg.theta_scale
            theta_owner[o] = float(nrng.lognormal(math.log(mu) - cfg.theta_sigma ** 2 / 2, cfg.theta_sigma))
        for p in net.parcels:
            for t in range(cfg.horizon_slots):
                phi[(p.pid, t)] = 1.0      # public slot profile (known to the platform)
                theta[(p.pid, t)] = theta_owner[p.owner] * phi[(p.pid, t)]
    else:
      for p in net.parcels:
        mu = cfg.theta_mean[p.kind] * cfg.theta_scale
        for t in range(cfg.horizon_slots):
            theta[(p.pid, t)] = float(nrng.lognormal(math.log(mu) - cfg.theta_sigma ** 2 / 2, cfg.theta_sigma))

    nodes = list(G.nodes)
    types = list(REQUEST_TYPES); shares = [REQUEST_TYPES[t]['share'] for t in types]
    requests, plans, carriers = [], [], []
    carrier_type = {}
    label2node = {G.nodes[n].get('label', n): n for n in G.nodes}
    fixed_by_c = {}
    for f in (fixed or []): fixed_by_c.setdefault(f['carrier'], []).append(f)
    n_car = len(fixed_by_c) if fixed else cfg.n_carriers
    for i in range(n_car):
        carriers.append(i)
        ctyp = rng.choices(types, shares)[0]
        if fixed: ctyp = fixed_by_c[i][0]['type']
        cgamma = rng.uniform(*REQUEST_TYPES[ctyp]['gamma']) * cfg.gamma_scale / 60.0
        carrier_type[i] = dict(type=ctyp, w=cgamma * 60.0)       # $/min
        options_per_req = []
        nreq = len(fixed_by_c[i]) if fixed else rng.randint(*cfg.req_per_carrier)
        for qk in range(nreq):
            if fixed:
                o, d = label2node[fixed_by_c[i][qk]['o']], label2node[fixed_by_c[i][qk]['d']]
            else:
              while True:
                o, d = rng.sample(nodes, 2)
                dist = math.hypot(G.nodes[o]['x'] - G.nodes[d]['x'], G.nodes[o]['y'] - G.nodes[d]['y'])
                if dist > 600: break
            if cfg.single_param:
                typ = ctyp; spec = REQUEST_TYPES[typ]; gamma = cgamma
            else:
                typ = rng.choices(types, shares)[0]; spec = REQUEST_TYPES[typ]
                gamma = rng.uniform(*spec['gamma']) * cfg.gamma_scale / 60.0      # $/s
            release = rng.randint(0, cfg.horizon_slots - 25) * cfg.slot
            if fixed: release = fixed_by_c[i][qk].get('release', 0) * cfg.slot
            pub_path = nx.shortest_path(Gpub, o, d, weight='time')
            pub_time = sum(G[a][b]['time'] for a, b in zip(pub_path, pub_path[1:]))
            pub_len = sum(G[a][b]['length'] for a, b in zip(pub_path, pub_path[1:]))
            deadline = release + pub_time * rng.uniform(*spec['slack'])
            lam = cfg.lateness_mult * gamma

            def cost(dep, ttime, length):
                arr = dep + ttime
                return (0.0 if cfg.single_param else cfg.energy_per_ft * length) + gamma * (arr - release) + lam * max(0.0, arr - deadline)
            base = cost(release, pub_time, pub_len)
            req = dict(id=len(requests), carrier=i, type=typ, o=o, d=d, release=release, deadline=deadline,
                       gamma=gamma, pub_time=pub_time, base_cost=base)
            requests.append(req)
            opts = [dict(saving=0.0, use={}, req=req['id'], path=pub_path, dep=release, time=pub_time)]
            gen = nx.shortest_simple_paths(G, o, d, weight='time')
            found = 0; seen_sets = set()
            for path in itertools.islice(gen, 200):
                if not any(G[a][b]['kind'] == 'private' for a, b in zip(path, path[1:])):
                    continue
                pset = frozenset(pid for a, b in zip(path, path[1:]) for pid, _ in G[a][b]['parcels'])
                if pset in seen_sets: continue          # keep route options with distinct parcel sets
                seen_sets.add(pset)
                ttime = sum(G[a][b]['time'] for a, b in zip(path, path[1:]))
                length = sum(G[a][b]['length'] for a, b in zip(path, path[1:]))
                for off in cfg.dep_offsets:
                    dep = release + off * cfg.slot
                    saving = base - cost(dep, ttime, length)
                    if saving <= 0: continue
                    use, guard, clock = {}, {}, dep
                    for a, b in zip(path, path[1:]):
                        e = G[a][b]
                        if e['kind'] == 'private':
                            frac0 = 0.0
                            for pid, frac in e['parcels']:
                                t0 = clock + frac0 * e['time']; t1 = clock + (frac0 + frac) * e['time']
                                for s in range(int(t0 // cfg.slot), int(t1 // cfg.slot) + 1):
                                    use[(pid, s)] = 1
                                for g in range(1, cfg.guard_slots + 1):
                                    guard[(pid, int(t1 // cfg.slot) + g)] = 1
                                frac0 += frac
                        clock += e['time']
                    guard = {r: c for r, c in guard.items() if r not in use and r[1] < cfg.horizon_slots}
                    if any(s >= cfg.horizon_slots for (_, s) in use): continue
                    opts.append(dict(saving=saving, use=use, guard=guard, req=req['id'], path=path, dep=dep, time=ttime))
                found += 1
                if found >= cfg.k_paths: break
            options_per_req.append(opts)
        # XOR plans = combinations of one option per request, excluding all-public
        cand = []
        for combo in itertools.product(*options_per_req):
            use, guard = {}, {}
            ok = True
            for op in combo:
                for r, c in op['use'].items():
                    use[r] = use.get(r, 0) + c
                for r, c in op.get('guard', {}).items():
                    guard[r] = guard.get(r, 0) + c
            guard = {r: c for r, c in guard.items() if r not in use}
            if any(use.get(r, 0) + guard.get(r, 0) > cfg.capacity for r in set(use) | set(guard)): ok = False
            if not ok or not use: continue
            val = sum(op['saving'] for op in combo)
            if val > 0: cand.append(dict(carrier=i, value=val, g=val / carrier_type[i]['w'], use=use, guard=guard, routes=combo))
        cand.sort(key=lambda p: -p['g'])           # rank by public effective time saving (report-independent)
        plans += cand[:cfg.max_plans]
    inst = Instance(cfg, plans, carriers, theta, owner_of, net.owners, requests, net)
    inst.carrier_type, inst.theta_owner, inst.phi = carrier_type, theta_owner, phi
    return inst
