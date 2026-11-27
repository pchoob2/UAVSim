"""Figures for the paper (matplotlib; PDF output sized to the elsarticle text width)."""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from . import figstyle as FS

PARCEL_FILL, PARCEL_EDGE, CORRIDOR = '#efe9b8', '#8a8466', '#9fe3ee'


def network_map(net, routes=None, fname=None, show_private=False, title=None, width=FS.TEXTWIDTH_IN, ax=None, scalebar=True, od_labels=True):
    """Map of parcels, public corridors and (optionally) the routes of executed plans.
    routes: list of (label, [node path], color)."""
    FS.apply()
    G = net.G
    xs = [G.nodes[n]['x'] for n in G]; ys = [G.nodes[n]['y'] for n in G]
    w = max(xs) - min(xs); h = max(ys) - min(ys)
    if ax is None:
        fig, ax = plt.subplots(figsize=(width, width * h / w * 1.02))
    else:
        fig = ax.figure
    for u, v, d in G.edges(data=True):
        if d['kind'] == 'public' and u < v:
            ax.plot([G.nodes[u]['x'], G.nodes[v]['x']], [G.nodes[u]['y'], G.nodes[v]['y']],
                    color=CORRIDOR, lw=7, solid_capstyle='round', zorder=1)
        elif d['kind'] == 'private' and show_private and u < v:
            ax.plot([G.nodes[u]['x'], G.nodes[v]['x']], [G.nodes[u]['y'], G.nodes[v]['y']],
                    color=FS.GRID, lw=0.4, zorder=1)
    for p in net.parcels:
        poly = getattr(p, 'polygon', None)
        if poly is None:
            x0, y0, x1, y1 = p.rect; poly = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        ax.add_patch(Polygon(poly, closed=True, fc=PARCEL_FILL, ec=PARCEL_EDGE, lw=0.5, zorder=2))
        cx = np.mean([q[0] for q in poly]); cy = np.mean([q[1] for q in poly])
        ax.text(cx, cy, getattr(p, 'label', f'P{p.pid + 1}'), ha='center', va='center', fontsize=7, color=FS.TEXT, zorder=3)
    for n in G:
        k = G.nodes[n]['kind']
        if k == 'intersection':
            ax.plot(G.nodes[n]['x'], G.nodes[n]['y'], 'h', ms=5, mfc='#c95a5a', mec='white', mew=0.5, zorder=4)
        elif k == 'od':
            ax.plot(G.nodes[n]['x'], G.nodes[n]['y'], 's', ms=5, mfc='#00a83a', mec='white', mew=0.5, zorder=5)
            if od_labels: ax.annotate(G.nodes[n]['label'], (G.nodes[n]['x'], G.nodes[n]['y']), xytext=(3, 3),
                        textcoords='offset points', fontsize=6.5, color=FS.TEXT, zorder=5)
    for k, (lab, path, col) in enumerate(routes or []):
        px = [G.nodes[n]['x'] for n in path]; py = [G.nodes[n]['y'] for n in path]
        ax.plot(px, py, color=col, lw=1.8, zorder=6, label=lab)
    if routes: ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.01), ncol=min(6, len(routes)), handlelength=1.2)
    # scale bar (ft)
    if scalebar:
        x0, y0 = min(xs), min(ys) - 0.05 * h
        ax.plot([x0, x0 + 528], [y0, y0], color=FS.TEXT, lw=1.2)
        ax.text(x0 + 264, y0 - 0.025 * h, '0.1 mi', ha='center', va='top', fontsize=7)
    ax.set_aspect('equal'); ax.axis('off')
    if title: ax.set_title(title)
    if fname: fig.savefig(fname)
    return fig, ax
