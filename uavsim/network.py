"""CBD airspace network: blocks, parcels, owners, public corridors and private links.

The synthetic generator reproduces the geometry of the Chicago CBD street grid
(blocks ~400 ft x 500 ft). `load_from_gis()` is the hook for the real Loop /
River North parcel and street data (to be supplied).
"""
from dataclasses import dataclass, field
import itertools
import math
import random
import networkx as nx


@dataclass
class Parcel:
    pid: int
    owner: int
    rect: tuple          # (x0, y0, x1, y1) in ft
    kind: str            # 'commercial' | 'residential'


@dataclass
class Network:
    G: nx.DiGraph                       # airspace graph
    parcels: list                       # list[Parcel]
    owners: dict                        # owner -> [parcel ids]
    intersections: list                 # node ids that are aerial intersections
    meta: dict = field(default_factory=dict)


def _segment_parcels(p, q, parcels_in_block, n_samples=40):
    """Parcels crossed by the straight segment p->q, in order of traversal,
    with the fraction of the segment inside each one."""
    out = []
    for s in range(n_samples):
        t = (s + 0.5) / n_samples
        x = p[0] + t * (q[0] - p[0]); y = p[1] + t * (q[1] - p[1])
        for par in parcels_in_block:
            x0, y0, x1, y1 = par.rect
            if x0 <= x <= x1 and y0 <= y <= y1:
                if out and out[-1][0] == par.pid:
                    out[-1][1] += 1.0 / n_samples
                else:
                    out.append([par.pid, 1.0 / n_samples])
                break
    return [(pid, frac) for pid, frac in out]


def synthetic_cbd(nx_blocks=6, ny_blocks=5, block_w=400.0, block_h=500.0,
                  parcels_per_side=(2, 2), multi_owner_share=0.3,
                  residential_share=0.3, seed=0):
    """Street grid of nx_blocks x ny_blocks blocks. Nodes: street intersections and
    block-edge midpoints. Public links run along streets; private links cross a block
    between two boundary nodes on different edges and traverse its parcels."""
    rng = random.Random(seed)
    G = nx.DiGraph()
    parcels, intersections = [], []
    node_of = {}

    def node(x, y, kind):
        key = (round(x, 3), round(y, 3))
        if key not in node_of:
            node_of[key] = len(node_of)
            G.add_node(node_of[key], x=x, y=y, kind=kind)
            if kind == 'intersection':
                intersections.append(node_of[key])
        return node_of[key]

    # intersections and edge midpoints
    for i in range(nx_blocks + 1):
        for j in range(ny_blocks + 1):
            node(i * block_w, j * block_h, 'intersection')
    for i in range(nx_blocks + 1):
        for j in range(ny_blocks):
            node(i * block_w, (j + 0.5) * block_h, 'midpoint')
    for i in range(nx_blocks):
        for j in range(ny_blocks + 1):
            node((i + 0.5) * block_w, j * block_h, 'midpoint')

    def add_public(a, b):
        xa, ya = G.nodes[a]['x'], G.nodes[a]['y']; xb, yb = G.nodes[b]['x'], G.nodes[b]['y']
        L = math.hypot(xb - xa, yb - ya)
        for u, v in ((a, b), (b, a)):
            G.add_edge(u, v, kind='public', length=L, parcels=[])

    # public corridors: split each street segment at its midpoint
    for i in range(nx_blocks + 1):
        for j in range(ny_blocks):
            a = node(i * block_w, j * block_h, 'intersection'); m = node(i * block_w, (j + .5) * block_h, 'midpoint')
            b = node(i * block_w, (j + 1) * block_h, 'intersection')
            add_public(a, m); add_public(m, b)
    for i in range(nx_blocks):
        for j in range(ny_blocks + 1):
            a = node(i * block_w, j * block_h, 'intersection'); m = node((i + .5) * block_w, j * block_h, 'midpoint')
            b = node((i + 1) * block_w, j * block_h, 'intersection')
            add_public(a, m); add_public(m, b)

    # parcels and private links, block by block
    pid = 0
    for i in range(nx_blocks):
        for j in range(ny_blocks):
            x0, y0 = i * block_w, j * block_h
            px, py = parcels_per_side
            block_parcels = []
            kind = 'residential' if rng.random() < residential_share else 'commercial'
            for a in range(px):
                for b in range(py):
                    r = (x0 + a * block_w / px, y0 + b * block_h / py,
                         x0 + (a + 1) * block_w / px, y0 + (b + 1) * block_h / py)
                    par = Parcel(pid, -1, r, kind)
                    parcels.append(par); block_parcels.append(par); pid += 1
            corners = [(x0, y0), (x0 + block_w, y0), (x0 + block_w, y0 + block_h), (x0, y0 + block_h)]
            mids = [(x0 + block_w / 2, y0), (x0 + block_w, y0 + block_h / 2),
                    (x0 + block_w / 2, y0 + block_h), (x0, y0 + block_h / 2)]
            # boundary nodes tagged by edge index (0 bottom,1 right,2 top,3 left)
            bnodes = []
            for e in range(4):
                c1, c2 = corners[e], corners[(e + 1) % 4]
                bnodes += [(node(*c1, 'intersection'), {e, (e - 1) % 4}),
                           (node(*mids[e], 'midpoint'), {e})]
            for (u, eu), (v, ev) in itertools.permutations(bnodes, 2):
                if eu & ev:
                    continue          # same street edge -> public link only
                pu = (G.nodes[u]['x'], G.nodes[u]['y']); pv = (G.nodes[v]['x'], G.nodes[v]['y'])
                L = math.hypot(pv[0] - pu[0], pv[1] - pu[1])
                crossed = _segment_parcels(pu, pv, block_parcels)
                if not G.has_edge(u, v) or G[u][v]['kind'] == 'public':
                    if not G.has_edge(u, v):
                        G.add_edge(u, v, kind='private', length=L, parcels=crossed)

    # owners: most own one parcel; a share own 2-3 adjacent parcels in a block
    owner = 0
    by_block = [parcels[k:k + px * py] for k in range(0, len(parcels), px * py)]
    for blk in by_block:
        idx = 0
        while idx < len(blk):
            size = 1
            if rng.random() < multi_owner_share:
                size = min(rng.choice([2, 3]), len(blk) - idx)
            for par in blk[idx:idx + size]:
                par.owner = owner
            owner += 1; idx += size
    owners = {}
    for par in parcels:
        owners.setdefault(par.owner, []).append(par.pid)
    return Network(G, parcels, owners, intersections,
                   meta=dict(nx_blocks=nx_blocks, ny_blocks=ny_blocks, block_w=block_w, block_h=block_h))


def load_from_gis(parcel_file, street_file):
    """Placeholder for the real CBD data (Cook County parcels clipped to the Loop /
    River North polygon, plus street centerlines). Needs geopandas/shapely."""
    raise NotImplementedError("Supply parcel and street files; see README.")


# ----------------------------------------------------------------------------------
# Real network: River North, Chicago (paper Figure 3), extracted by extract_map.py
# ----------------------------------------------------------------------------------
def _pip(px, py, poly):
    n, c = len(poly), False
    for i in range(n):
        (x1, y1), (x2, y2) = poly[i], poly[(i + 1) % n]
        if (y1 > py) != (y2 > py) and px < (x2 - x1) * (py - y1) / (y2 - y1) + x1:
            c = not c
    return c


def _dist_seg(px, py, a, b):
    (x1, y1), (x2, y2) = a, b
    dx, dy = x2 - x1, y2 - y1
    t = 0.0 if dx == dy == 0 else max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / (dx * dx + dy * dy)))
    return math.hypot(px - x1 - t * dx, py - y1 - t * dy)


def _dist_poly(px, py, poly):
    if _pip(px, py, poly):
        return 0.0
    return min(_dist_seg(px, py, poly[i], poly[(i + 1) % len(poly)]) for i in range(len(poly)))


def load_river_north(path=None, residential_share=0.3, gap_tol=25.0, street_margin=45.0,
                     owners_merge=None, seed=0):
    """Airspace graph of the paper's River North network.

    Nodes: 24 signalized intersections, street-segment midpoints, and the 12 OD points.
    Public links run along the 10 street corridors. A private link joins two nodes on
    different edges of the same block if the straight segment stays over participating
    parcels (allowing `gap_tol` ft gaps between adjacent parcels and `street_margin` ft at
    each end where the segment leaves the street corridor). Each parcel is its own owner
    unless `owners_merge` (list of lists of parcel labels) groups parcels under one owner."""
    import json, os
    path = path or os.path.join(os.path.dirname(__file__), 'data', 'river_north.json')
    D = json.load(open(path))
    rng = random.Random(seed)
    G = nx.DiGraph()
    I = {(int(n['id'][1]), int(n['id'][2])): (n['x'], n['y']) for n in D['intersections']}
    nr, nc = 1 + max(r for r, _ in I), 1 + max(c for _, c in I)
    nid = {}

    def add_node(key, x, y, kind, **kw):
        if key not in nid:
            nid[key] = len(nid); G.add_node(nid[key], x=x, y=y, kind=kind, label=key, **kw)
        return nid[key]
    for (r, c), (x, y) in I.items():
        add_node(f'I{r}{c}', x, y, 'intersection', street=(D['ew_streets'][r], D['ns_streets'][c]))
    # street segments: ('ew', r, c) joins I[r,c]-I[r,c+1]; ('ns', r, c) joins I[r,c]-I[r+1,c]
    segs = {}
    for r in range(nr):
        for c in range(nc - 1): segs[('ew', r, c)] = (I[(r, c)], I[(r, c + 1)])
    for c in range(nc):
        for r in range(nr - 1): segs[('ns', r, c)] = (I[(r, c)], I[(r + 1, c)])
    on_seg = {s: [] for s in segs}     # (t along segment, node)
    for s, (a, b) in segs.items():
        on_seg[s] += [(0.0, nid[f'I{s[1]}{s[2]}']),
                      (1.0, nid[f'I{s[1] + (s[0] == "ns")}{s[2] + (s[0] == "ew")}'])]
        m = add_node(f'M_{s[0]}{s[1]}{s[2]}', (a[0] + b[0]) / 2, (a[1] + b[1]) / 2, 'midpoint')
        on_seg[s].append((0.5, m))
    for od in D['ods']:
        s = min(segs, key=lambda s: _dist_seg(od['x'], od['y'], *segs[s]))
        (x1, y1), (x2, y2) = segs[s]
        t = ((od['x'] - x1) * (x2 - x1) + (od['y'] - y1) * (y2 - y1)) / ((x2 - x1) ** 2 + (y2 - y1) ** 2)
        t = min(max(t, 0.02), 0.98)
        on_seg[s].append((t, add_node(od['id'], x1 + t * (x2 - x1), y1 + t * (y2 - y1), 'od')))
    for s, lst in on_seg.items():
        lst.sort()
        for (_, u), (_, v) in zip(lst, lst[1:]):
            L = math.hypot(G.nodes[v]['x'] - G.nodes[u]['x'], G.nodes[v]['y'] - G.nodes[u]['y'])
            for a, b in ((u, v), (v, u)):
                G.add_edge(a, b, kind='public', length=L, parcels=[])
    # parcels
    labels = [p['id'] for p in D['parcels']]
    order = sorted(range(len(labels)), key=lambda k: int(labels[k][1:]))
    parcels = []
    for pid, k in enumerate(order):
        poly = [tuple(p) for p in D['parcels'][k]['polygon']]
        kind = 'residential' if rng.random() < residential_share else 'commercial'
        par = Parcel(pid, pid, (min(x for x, _ in poly), min(y for _, y in poly), max(x for x, _ in poly), max(y for _, y in poly)), kind)
        par.label, par.polygon = labels[k], poly
        par.centroid = (sum(x for x, _ in poly) / len(poly), sum(y for _, y in poly) / len(poly))
        parcels.append(par)
    # blocks and private links
    for r in range(nr - 1):
        for c in range(nc - 1):
            quad = [I[(r, c)], I[(r, c + 1)], I[(r + 1, c + 1)], I[(r + 1, c)]]
            bp = [p for p in parcels if _pip(*p.centroid, quad)]
            if not bp: continue
            for p in bp: p.block = (r, c)          # city block (between consecutive streets)
            edges = [('ew', r, c), ('ns', r, c + 1), ('ew', r + 1, c), ('ns', r, c)]
            bnodes = {}
            for e, s in enumerate(edges):
                for _, n in on_seg[s]: bnodes.setdefault(n, set()).add(e)
            for u, v in itertools.permutations(bnodes, 2):
                if bnodes[u] & bnodes[v]: continue
                pu = (G.nodes[u]['x'], G.nodes[u]['y']); pv = (G.nodes[v]['x'], G.nodes[v]['y'])
                L = math.hypot(pv[0] - pu[0], pv[1] - pu[1]); ns = max(20, int(L / 10))
                seq, ok = [], True
                for k in range(ns):
                    t = (k + 0.5) / ns; x = pu[0] + t * (pv[0] - pu[0]); y = pu[1] + t * (pv[1] - pu[1])
                    hit = next((p for p in bp if _pip(x, y, p.polygon)), None)
                    if hit is None:
                        dmin, near = min((_dist_poly(x, y, p.polygon), p) for p in bp)
                        if dmin <= gap_tol: hit = near
                        elif min(t, 1 - t) * L <= street_margin: continue
                        else: ok = False; break
                    if seq and seq[-1][0] == hit.pid: seq[-1][1] += 1.0 / ns
                    else: seq.append([hit.pid, 1.0 / ns])
                if ok and seq:
                    G.add_edge(u, v, kind='private', length=L, parcels=[(p, f) for p, f in seq])
    owners = {}
    if owners_merge:
        lab2pid = {p.label: p.pid for p in parcels}
        for o, group in enumerate(owners_merge):
            for lab in group: parcels[lab2pid[lab]].owner = 1000 + o
    for p in parcels: owners.setdefault(p.owner, []).append(p.pid)
    od_nodes = {G.nodes[n]['label']: n for n in G.nodes if G.nodes[n]['kind'] == 'od'}
    return Network(G, parcels, owners, [n for n in G.nodes if G.nodes[n]['kind'] == 'intersection'],
                   meta=dict(source=path, od_nodes=od_nodes, nr=nr, nc=nc))
