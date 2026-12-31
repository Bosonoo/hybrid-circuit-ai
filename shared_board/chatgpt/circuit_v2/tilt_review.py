"""TILTCHECK. Reconstruct the displays from the three finite investigations.

No prose, model, data download or scientific dependencies needed. The program
verifies submitted figure data or writes a report to standard output. Integer
tests on CSV columns use the documented decimal display units. Full replay of
the three interval programs is separate and recommended.
"""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from math import comb, e, exp, factorial, log, log2


def panel_data():
    out = []
    for i in range(14, 37):
        p = i / 100
        out.append([f'{p:.2f}', f'{exp(-4*(p*log(p)+(1-p)*log(1-p))):.10f}'])
    assert abs(float(out[11][1])-256/27) < 1e-10
    sums = []
    for k in range(1, 4):
        def cdf(x):
            return sum(exp(-x)*x**j/factorial(j) for j in range(k))
        lo, hi = 0., float(2*k)
        for _ in range(60):
            mid = (lo+hi)/2
            if cdf(mid) > .5:
                lo = mid
            else:
                hi = mid
        assert abs(cdf(hi)-.5) < 2e-14
        sums.append([f'{hi:.10f}', [f'{exp(-hi)*hi**j/factorial(j):.10f}' for j in range(9)]])
    A = log2(4/e)
    B = log2(27/(2*e*e))
    phase = [f'{v:.10f}' for v in (A, B, B-A, 2*(A+B)/3, (2+2*A+B)/4)]
    costs = [[a, b, int(a+b < 3)] for a, b in ((1, 1), (1, 1.5), (1, 2), (1.5, 1.5))]
    return [out, sums, costs, phase]

METRICS = Path(__file__).resolve().parent / 'metrics'


def rows(family, name):
    label = f"tiltcut_{family}_{name}_"
    files = sorted(METRICS.glob(label+"???.csv"))
    assert files
    cols = None
    for i, path in enumerate(files, 1):
        assert path.name == label + f"{i:03}.csv"
        with path.open(newline='', encoding="utf-8") as f:
            src = csv.DictReader(f)
            if cols is None:
                cols = src.fieldnames
            assert src.fieldnames == cols
            for t in src:
                yield {k: (int(v) if v.lstrip('-').isdigit() and k != 'sha256' else v)
                       for k, v in t.items()}


def group(counts):
    return [f"{n:,}" for n in counts]


def band(t, col, factor=1):
    """Two decimal places, using endpoints rather than float rounding."""
    a = (t[col+'_low']*factor+50_000_000)//100_000_000
    b = (t[col+'_high']*factor+50_000_000)//100_000_000
    assert a == b
    return f'{a//100:,}.{a%100:02}'


def stair():
    caps, grid, switches = [list(rows('stair', n)) for n in ('caps', 'costs', 'switch')]
    assert len(caps) == 4991 == len(set((t['n'], t['m']) for t in caps))
    assert sum(t['terms'] for t in caps) == 40498
    assert all(t['mask'] == 1 << t['winner'] for t in caps)
    assert sum(t['joint'] for t in caps) == 4856
    assert sum(t['winner'] == t['r'] for t in caps) == 3760
    assert sum(t['leading'] == t['r'] and not t['joint'] for t in caps) == 134
    assert sum(t['finite'] for t in caps) == 1024
    assert all(t['winner'] == t['r'] for t in caps if t['finite'])
    assert sum(t['m'] <= t['n']+1 for t in caps) == 3559
    assert all(t['winner'] in (0, t['r']) for t in caps if t['m'] <= t['n']+1)
    assert len(switches) == 96
    by_m = {}
    for t in switches:
        assert t['range_ok'] and t['face_above'] == int(t['index'] >= 0)
        assert t['n'] == t['switch'] + t['index']
        if t['face_above']:
            assert t['face_low'] > t['single_high']
        else:
            assert t['face_high'] < t['single_low']
        by_m.setdefault(t['m'], {})[t['index']] = t['switch']
    assert len(by_m) == 32 and all(sorted(d) == [-1,0,1] and len(set(d.values())) == 1
                                   for d in by_m.values())
    assert by_m[1048575][0] == 1425176
    data = []
    for t in sorted([t for t in caps+switches if t['m']==255 and t['n'] in (255,349,350,351)],
                    key=lambda t: t['n']):
        if data and int(data[-1][0]) == t['n']:
            assert data[-1][1:3] == [band(t, 'face'), band(t, 'single')]
            continue
        label = "Face" if t['face_low'] > t['single_high'] else "Halves"
        data.append([str(t['n']), band(t, 'face'), band(t, 'single'), label])
    assert [r[0] for r in data] == ['255', '349', '350', '351']
    C = .5+e**2-4.5*e
    plot = []
    for j in range(5, 21):
        m = 2**j-1
        ordinate = by_m[m][0]-e*m/2
        plot.append([j, f'{ordinate-1:.6f}', f'{ordinate:.6f}', f'{j-1+C:.6f}'])
    assert sum(t['shapes'] for t in grid) == 12017
    assert sum(t['shape'] for t in grid) == 116
    assert all(t['shapes'] == t['shape']+t['below'] and not (t['above'] or t['overlap'])
               for t in grid)
    return data, plot


def binary():
    caps, grid, verts = [list(rows('three', n)) for n in ('caps', 'costs', 'vertices')]
    assert len(caps) == 3175 and sum(t['terms'] for t in caps) == 136471
    assert sum(t['unique_shapes'] for t in caps) == 130121 and all(t['top']==1 for t in caps)
    tally = Counter(t['labels'][0] for t in caps)
    assert tally == {'1':2027, '2':990, '3':158}
    assert sum(t['dropped']=='above' for t in caps) == 90
    assert all(t['dropped'] in ('identity','above') for t in caps)
    small, = [t for t in caps if (t['n'], t['m']) == (11, 60)]
    assert small['best'] == '0.0.10.0.1.0.0'
    assert small['full_low']*32 > 52241*10**8 and small['plain_high']*32 < 49811*10**8
    for extra in (0,24):
        seq = sorted((t['j'], t['labels'][0]) for t in caps if t['j'] and t['extension']==extra)
        assert seq == [(j, '2' if j < 7 else '3') for j in range(3,18)]
    pairs = {}
    hist = []
    for extra in (0,100):
        matched = {}
        for t in grid:
            if t['extra'] == extra:
                matched[t['n'],t['m']] = t
                assert not (t['above'] or t['overlap'])
        assert len(matched) == 4802
        pairs[extra] = matched
        hist.append(group([extra]+[sum(t[col] for t in matched.values())
                                  for col in ('shapes','below','identity','above','overlap')]))
    a, b = pairs[0], pairs[100]
    assert a.keys() == b.keys()
    assert sum(a[k]['target_high'] < b[k]['target_low'] for k in a) == 26
    assert not any(a[k]['target_low'] > b[k]['target_high'] for k in a)
    assert sorted(k for k in a if a[k]['identity'] > b[k]['identity']) == [(9,28),(16,14)]
    assert len(verts) == 1158 and sum(t['members'] for t in verts) == 630552
    comp = []
    for key, name in [('own','Separate minima'),('at_thirds','Common tilt')]:
        assert not any(t[key+'_overlap'] for t in verts)
        cols = [sum(t[key+'_'+c] for t in verts) for c in ('above','below','identity','exact_tie')]
        assert sum(cols) == 630552
        assert max(t['a']/t['h'] for t in verts if t[key+'_above']) == .8
        comp.append([name]+group(cols+[sum(1 for t in verts if t[key+'_above'])]))
    assert sum(t['members'] for t in verts if t['ratio_over_91']) == 100128
    return hist, comp


def other():
    hist = Counter()
    saw = False
    for t in rows('prism','boxes'):
        q = t['q']
        assert t['smaller'] in ('above', 'identity')
        assert not (t['comp_below'] or t['comp_overlap'] or t['comp_tie'])
        hist[q, 'cases'] += 1
        hist[q, 'terms'] += t['terms']
        hist[q, t['smaller']] += 1
        hist[q, 'power'] += t['power']
        hist[q, 'operation'] += t['comp_above']
        if t['power']:
            assert t['smaller'] == 'identity'
        if (q,t['n'],t['m']) == (3,6,32):
            saw = True
            assert t['size']==27 and t['shapes']=='3.0.3' and t['exact_shapes']=='1.5.0'
            assert t['low']*27 == t['high']*27 == 3645*10**9 and t['at_high']*27 < 34312*10**8
    assert saw
    sizes = []
    for q in (3,4,5):
        assert hist[q,'power'] == 528
        sizes.append(group([q]+[hist[q,c] for c in ('terms','cases','above','identity','operation')]))
    assert sum(hist[q,'terms'] for q in (3,4,5)) == 652148
    assert sum(hist[q,'cases'] for q in (3,4,5)) == 158143
    grids = []
    rows_cost = list(rows('prism','costs'))
    for q, scale, top in ((3,3,10),(4,2,9),(5,2,6)):
        site = comb(q-1+scale,scale)
        generated = sum(comb(n+site-1,n) for n in range(4,top+1))
        relevant = [t for t in rows_cost if t['q']==q]
        assert all(t['grid']==scale and t['total']==t['identity']+t['below']
                   and not (t['above'] or t['overlap'] or t['tie']) for t in relevant)
        grids.append([str(q),str(scale),f'4–{top}']+
                     group([generated]+[sum(t[c] for t in relevant) for c in ('total','identity','below')]))
    assert sum(t['boxes'] for t in rows_cost)==893
    ext = list(rows('prism','extended'))
    assert len(ext) == 595 and sum(t['low'] > t['face_high'] for t in ext) == 530
    for t in ext:
        if t['low'] <= t['face_high']:
            assert t['shapes'] == '.'.join(map(str,[t['d'],0,t['n']-t['d']]))
    return sizes, grids


def displays():
    data, plot = stair()
    hist, comp = binary()
    sizes, grids = other()
    d = dict(zip(('tietwo','plaw','costtypes','phaseplot'),panel_data(),strict=True))
    d['switchplot'] = plot
    d['switchcase'] = data
    d['grids'] = hist
    d['vertices'] = comp
    d['sizes'] = sizes
    d['prism'] = grids
    return d


def main():
    if not __debug__:
        raise RuntimeError("Keep assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', type=Path, help='compare with the article display file')
    args = parser.parse_args()
    d = displays()
    if args.check is not None:
        given = json.loads(args.check.read_text(encoding='utf8'))
        # families is the categorical definition of the three constructions.
        assert set(given) == set(d)|{'families'}
        for name, data in d.items():
            item = given[name]
            assert item.get('data', item.get('series')) == data, name
        print("All ten numerical displays match")
    else:
        print(json.dumps(d, indent=2))


if __name__ == '__main__':
    main()
