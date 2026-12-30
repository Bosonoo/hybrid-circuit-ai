"""SOURCEHULL. Realizable old rows and worst critical-fraction ratios.

The permitted old columns are conv(0,C). An output row is an attention
address. A coordinate is a word position plus one particular wrong letter.
All decisions about support, winners, bounds and vertices use exact arithmetic.
The game solver module validates finite optima on the original columns.
"""
from fractions import Fraction as F
from hashlib import sha256
from math import gcd, lcm, prod
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import coattain as co


def dot(a, b):
    assert len(a) == len(b)
    return sum(x*y for x, y in zip(a, b))


def primitive(ray):
    q = gcd(*ray)
    assert q > 0
    return tuple(x//q for x in ray)


def minimal(items):
    """Delete duplicates and weakly larger vectors. All weights are nonnegative."""
    bottom = []
    for row in sorted(set(items), key=lambda x: (sum(x), x)):
        if not any(all(z <= w for z, w in zip(other, row)) for other in bottom):
            bottom.append(row)
    return sorted(bottom)


def vertices(columns, h, check=lambda: None, reverse=False):
    """Vertices of {a>=0 : C a >= h} by homogeneous double description.

    Add a last (scale) coordinate. At every cut the cone is pointed and has
    strict interior, since C contains the all-ones target. Active supports
    include the original positive orthant. The common-face test is exact.
    """
    assert (1,)*len(h) in columns
    width = len(columns)+1
    sides = minimal([(*row, -z) for row, z in zip(zip(*columns), h)
                     if min(*row, -z) < 0])
    sides.sort(key=lambda s: (-s[-1], sum(k != 0 for k in s), s), reverse=reverse)
    rays = {tuple(int(i == j) for j in range(width)): 1 << i for i in range(width)}
    for offset, line in enumerate(sides, width):
        check()
        items = list(rays.items())
        signs = [dot(v, line) for v, _ in items]
        plus = [i for i, z in enumerate(signs) if z > 0]
        minus = [i for i, z in enumerate(signs) if z < 0]
        assert plus
        if not minus:
            continue
        nxt = {v: mask | (int(signs[i] > 0) << offset)
               for i, (v, mask) in enumerate(items) if signs[i] >= 0}
        all_bits = (1 << offset)-1
        ray_bits = (1 << len(items))-1
        # touches[t] stores the rays *not* on the corresponding hyperplane.
        touches = [0]*offset
        for k, (_, mask) in enumerate(items):
            while mask:
                bit = mask & -mask
                touches[bit.bit_length()-1] |= 1 << k
                mask -= bit
        for i in plus:
            a, first = items[i]
            for j in minus:
                b, second = items[j]
                face = first | second
                common = all_bits ^ face
                if common.bit_count() < width-2:
                    continue
                others = ray_bits ^ (1 << i) ^ (1 << j)
                while common and others:
                    bit = common & -common
                    others &= ~touches[bit.bit_length()-1]
                    common -= bit
                if others:
                    continue
                v = primitive(tuple(signs[i]*y-signs[j]*x for x, y in zip(a, b)))
                assert dot(v, line) == 0 and v not in nxt
                nxt[v] = face
            if i % 32 == 0:
                check()
        rays = nxt
    result = sorted(z for z in rays if z[-1])
    assert result
    for z in result:
        assert min(z) >= 0 and all(dot(z[:-1], row) >= q*z[-1]
                                  for row, q in zip(zip(*columns), h))
    return result


def poly(columns, h, check=lambda: None, reverse=False):
    """Return the Pareto-minimal dominating vectors and their exact lifts."""
    frontier = {}
    coeff = vertices(columns, h, check, reverse)
    for a in coeff:
        point = tuple(F(dot(row, a[:-1]), a[-1]) for row in zip(*columns))
        frontier.setdefault(point, a)
    return {v:frontier[v] for v in minimal(frontier)}, coeff


def ray_certificate(bank, h):
    """Recover the improving ray when the integer matrix game has no finite price.

    Use Bland's rule with exact tableau minors as in coattain. A nonpositive
    entering column yields a feasible displacement of the original variables.
    """
    best = {}
    for i, row in enumerate(bank):
        if row not in best or h[best[row]] < h[i]:
            best[row] = i
    ids = sorted(best.values())
    n, k = len(bank[0]), len(ids)
    tab = [[bank[i][j] for i in ids]+[int(j == r) for r in range(n)]+[1] for j in range(n)]
    tab.append([-h[i] for i in ids]+[0]*(n+1))
    basic = list(range(k, k+n))
    t = 1
    seen = set()
    while True:
        assert tuple(basic) not in seen
        seen.add(tuple(basic))
        col = next(i for i, cost in enumerate(tab[-1][:-1]) if cost < 0)
        rows = [j for j, line in enumerate(tab[:-1]) if line[col] > 0]
        if not rows:
            ray = [0]*len(bank)
            if col < k:
                ray[ids[col]] = t
            for j, base in enumerate(basic):
                if base < k:
                    ray[ids[base]] = -tab[j][col]
            ray = primitive(ray)
            assert min(ray) >= 0 and dot(h, ray) > 0
            assert all(dot(line, ray) <= 0 for line in zip(*bank))
            return ray
        j = min(rows, key=lambda u: (F(tab[u][-1], tab[u][col]), basic[u]))
        pivot = tab[j][col]
        for k0, line in enumerate(tab):
            if k0 != j:
                raw = [x*pivot-y*line[col] for x, y in zip(line, tab[j])]
                assert all(not v % t for v in raw)
                tab[k0] = [v//t for v in raw]
        basic[j], t = col, pivot


def price(points, target):
    """Return a rational optimum and its certificate, or None and a ray."""
    scale = lcm(*(v.denominator for c in points for v in c))
    bank = tuple(tuple(int(v*scale) for v in col) for col in zip(*points))
    try:
        value, (u, v, t), _ = co.solve(bank, scale, target)
    except ValueError as e:
        if "unbounded" not in str(e):
            raise
        ray = ray_certificate(bank, target)
        return None, ray, 0, (ray,)
    return value, u, t, (u, v, t)


def supremum(groups, H, check=lambda: None):
    """Maximum LP over one vertex per word. Lower envelopes are safe cuts.

    Each group is a dictionary keyed by its undominated vectors. At a node
    add the componentwise minima in every group as universal constraints,
    then check whether any group excludes the optimizing point (or ray).
    Branch only on such a group. Count every node, including closed roots.
    """
    assert max(H) > 0
    constants = tuple(sorted({tuple(min(row) for row in zip(*g)) for g in groups}))
    log = sha256()
    stats = [0, 0, 0]
    witness = None
    best = F(0)

    def visit(chosen):
        nonlocal best, witness
        check()
        points = constants + tuple(g[1] for g in chosen)
        upper, u, t, proof = price(points, H)
        stats[0] += 1
        log.update(repr((chosen, proof)).encode("ascii"))
        if upper is not None and upper <= best:
            stats[1] += 1
            return
        x = [(j, v) for j, v in enumerate(u) if v]
        accepted, bad = [], []
        for i, group in enumerate(groups):
            take = next((v for v in group if sum(v[j]*a for j, a in x) <= t), None)
            if take is None:
                bad.append((len(group), i))
            else:
                accepted.append(take)
        if not bad:
            witness = (u, t, tuple(accepted))
            best = upper
            return
        _, index = min(bad)
        assert index not in {p[0] for p in chosen}
        stats[2] += 1
        for vertex in groups[index]:
            visit(chosen+[(index, vertex)])
            if best is None:
                break
    visit([])
    assert witness is not None and (best is None or best >= 1)
    return best, witness, stats, log.hexdigest()


def realize(columns, incoming, groups, optimum, witness):
    """Construct two legal old banks and compute the true ratios by fresh LPs."""
    u, t, points = witness
    target = tuple(map(max, zip(*incoming)))
    heights = dot(u, target)
    assert heights > 0
    if optimum is not None:
        assert t and heights == optimum*t
    else:
        assert not t
    lifts = []
    for w, d, group in zip(incoming, points, groups):
        assert all(x >= y for x, y in zip(d, w)) and dot(d, u) <= t
        a = group[d]
        assert min(a) >= 0 and a[-1] > 0
        assert all(dot(c, a[:-1]) == score*a[-1] for c, score in zip(zip(*columns), d))
        lifts.append(a)
    # Candidate scaling and weak positive row. One column per permitted atom.
    # Realization includes the zero (unwritten) atom as residual mass.
    mass = max([F(1)]+[F(sum(a[:-1]), a[-1]) for a in lifts])
    ratios = []
    for level in (32, 2048):
        y = ([F(v,t) for v in u] if t else [F(v*level, heights) for v in u])
        small = min(F(1), 1/sum(y))
        rho = F(1,level)/mass
        assert all(dot(y, p) <= 1 for p in points)
        assert rho*mass <= 1
        bank = tuple(tuple(rho*v for v in w) for w in points)+((rho*small,)*len(target),)
        assert len(bank) == len(incoming)+1 and dot(bank[-1], y) <= rho
        fixed = price(bank, target)[0]
        adaptive = max(price(bank, h)[0] for h in incoming)
        assert fixed*rho >= dot(y, target) and 0 < adaptive*rho <= 1
        ratio = (1+fixed)/(1+adaptive)
        assert ratio >= (rho+dot(y, target))/(rho+1)
        if optimum is not None:
            assert ratio <= optimum and ratio >= optimum*level/(level+1)
        else:
            assert ratio > level-1
        ratios.append(ratio)
    assert ratios[0] <= ratios[1] or optimum is None
    return tuple(ratios), tuple(lifts)


def encode(old, incoming, rivals=26):
    """Letter id 0 is a match. Remove only identical old-and-new constraints."""
    assert old and incoming
    size = len(old[0])
    assert (0,)*size in old and rivals >= 1
    assert all(len(w) == size and min(w) >= 0 and max(w) <= rivals
               for w in (*old, *incoming))
    old, incoming = sorted(set(old)), sorted(set(incoming))
    data = []
    for j in range(size):
        for letter in range(1, rivals+1):
            left = tuple(int(w[j] == 0)-int(w[j] == letter) for w in old)
            right = tuple(int(w[j] == letter)-int(w[j] == 0) for w in incoming)
            if (left,right) not in data:
                data.append((left, right))
    columns = tuple(zip(*(z[0] for z in data)))
    atoms = tuple(zip(*(z[1] for z in data)))
    assert len(set(atoms)) == len(incoming)
    return columns, atoms


def bound(old, new, rivals=26, rows=32, check=lambda: None, reverse=False):
    columns, atoms = encode(old, new, rivals)
    assert len(atoms)+1 <= rows
    target = tuple(map(max, zip(*atoms)))
    assert max(target) > 0
    groups, rays = {}, {}
    for w in (atoms[::-1] if reverse else atoms):
        groups[w], rays[w] = poly(columns, w, check, reverse)
    prepared = [groups[w] for w in atoms]
    value, witness, stats, receipt = supremum(prepared, target, check)
    ratios, lifts = realize(columns, atoms, prepared, value, witness)
    ur, t, _ = witness
    sizes = [len(g) for g in prepared]
    vertexdata = [rays[w] for w in atoms]
    digest = sha256(repr((columns, atoms, vertexdata)).encode("ascii")).hexdigest()
    stamp = sha256(repr((ur, t, lifts)).encode("ascii")).hexdigest()
    return dict(old=len(columns), new=len(atoms), constraints=len(target),
                vertices=sum(map(len,vertexdata)), frontier=sum(sizes), product=prod(sizes),
                nodes=stats[0], cut=stats[1], branched=stats[2], support=sum(v>0 for v in ur),
                factor="inf" if value is None else str(value),
                example1=str(ratios[0]), example2=str(ratios[1]),
                geometry=digest, search=receipt, witness=stamp)
