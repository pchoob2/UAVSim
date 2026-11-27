"""One-off extraction of the River North network (paper Figure 3) from the vector PDF.

Reads the filled polygons and markers drawn by ArcGIS on the map page and writes
data/river_north.json with coordinates in feet (x east, y north). Scale from the
map's scale bar: 0 to 0.1 mi spans 95.3 pt, i.e. 5.54 ft/pt."""
import json, sys
import pdfplumber

PDF = sys.argv[1] if len(sys.argv) > 1 else 'paper.pdf'
PAGE = int(sys.argv[2]) if len(sys.argv) > 2 else 19
OUT = sys.argv[3] if len(sys.argv) > 3 else 'data/river_north.json'
YEL, CYAN, RED, GREEN = (0.929, 0.925, 0.702), (0.542, 0.922, 0.953), (0.902, 0.0, 0.0), (0.0, 0.858, 0.0)
X0, Y0, FT_PER_PT = 102.0, 381.0, 528.0 / (197.3 - 102.0)
# streets in map order (paper Figure 3): south->north for E-W streets, west->east for N-S streets
EW = ['Illinois St', 'Grand Ave', 'Ohio St', 'Ontario St']
NS = ['State St', 'Wabash Ave', 'Rush St', 'Michigan Ave (W)', 'Michigan Ave (E)', 'St. Clair St']


def ft(x, y):
    return round((x - X0) * FT_PER_PT, 1), round((Y0 - y) * FT_PER_PT, 1)


def color(c):
    return tuple(round(v, 3) for v in c) if isinstance(c, (list, tuple)) else c


def main():
    pg = pdfplumber.open(PDF).pages[PAGE - 1]
    legend = (225, 80, 420, 125)                     # legend box (pt) to exclude
    inleg = lambda b: legend[0] < b[0] < legend[2] and legend[1] < b[1] < legend[3]
    shapes = {'parcel': [], 'signal': [], 'od': []}
    for o in pg.curves + pg.rects:
        if not o.get('fill'): continue
        c = color(o.get('non_stroking_color'))
        cx, cy = (o['x0'] + o['x1']) / 2, (o['top'] + o['bottom']) / 2
        if inleg((cx, cy)): continue
        pts = o.get('pts') or [(o['x0'], o['top']), (o['x1'], o['top']), (o['x1'], o['bottom']), (o['x0'], o['bottom'])]
        if c == YEL: shapes['parcel'].append([ft(*p) for p in pts])
        elif c == RED: shapes['signal'].append(ft(cx, cy))
        elif c == GREEN: shapes['od'].append(ft(cx, cy))
    words = [(w['text'], *ft((w['x0'] + w['x1']) / 2, (w['top'] + w['bottom']) / 2)) for w in pg.extract_words()
             if 130 < w['top'] < 370]

    def inside(px, py, poly):
        n, c = len(poly), False
        for i in range(n):
            (x1, y1), (x2, y2) = poly[i], poly[(i + 1) % n]
            if (y1 > py) != (y2 > py) and px < (x2 - x1) * (py - y1) / (y2 - y1) + x1: c = not c
        return c
    parcels = []
    for poly in shapes['parcel']:
        lab = [t for t, x, y in words if t.startswith('P') and t[1:].isdigit() and inside(x, y, poly)]
        parcels.append(dict(id=lab[0] if lab else None, polygon=poly))
    # signals -> 4 x 6 grid of intersections
    sig = sorted(shapes['signal'], key=lambda p: p[1])
    rows = [sorted(sig[k:k + 6]) for k in range(0, 24, 6)]       # south -> north
    inters = [dict(id=f'I{r}{c}', x=p[0], y=p[1], ew=EW[r], ns=NS[c]) for r, row in enumerate(rows) for c, p in enumerate(row)]
    ods = []
    for x, y in shapes['od']:
        lab = min(((t, (tx - x) ** 2 + (ty - y) ** 2) for t, tx, ty in words if '_' in t), key=lambda z: z[1])[0]
        ods.append(dict(id=lab, x=x, y=y))
    json.dump(dict(units='ft', source='Figure 3 of the manuscript (ArcGIS export)', ft_per_pt=FT_PER_PT,
                   ew_streets=EW, ns_streets=NS, intersections=inters, parcels=parcels, ods=ods),
              open(OUT, 'w'), indent=1)
    print(len(parcels), 'parcels;', len(inters), 'intersections;', len(ods), 'OD points ->', OUT)


if __name__ == '__main__':
    main()
