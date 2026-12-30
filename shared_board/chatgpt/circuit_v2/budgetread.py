"""BUDGETREAD | extremal pre-commitment under positive margin constraints.

The returned witnesses include every old coefficient, the rival multiplier
for the static objective and independently checked price certificates. The
published table stores their digests. Use --example in budgetread_study.py
to display an individual construction.
"""
from fractions import Fraction as F
from hashlib import sha256
from math import prod
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sourcehull as sh


def signature(x):
    return sha256(repr(x).encode("ascii")).hexdigest()


def capped(columns, h, b, check=lambda: None, reverse=False):
    """Exact extreme points of a>=0, Ca>=h, sum a<=b, integer b>=1."""
    assert type(b) is int and b >= 1 and max(h) <= 1 and min(h) >= -1
    if b == 1:
        # A non-target word has a +1 somewhere and -1 outside its
        # mismatched sites. A perfect word has only -1 entries.
        pts = []
        if max(h) == -1:
            pts.append((0,)*len(columns)+(1,))
        else:
            assert max(h) == 1
        for i, c in enumerate(columns):
            if all(x >= y for x, y in zip(c, h)):
                pts.append(tuple(int(i == j) for j in range(len(columns)))+(1,))
        assert pts
        return sorted(pts)
    # Include -sum(a) >= -b. An artificial column of ones allows the
    # unmodified enumeration routine to be used. The face where its
    # nonnegative coefficient is zero is exactly the desired polytope.
    lifted = tuple((*col, -1) for col in columns)+((1,)*(len(h)+1),)
    vv = sh.vertices(lifted, (*h,-b), check, reverse)
    result = [(*v[:-2],v[-1]) for v in vv if v[-2] == 0]
    assert result and all(sum(v[:-1]) <= v[-1]*b for v in result)
    return result


def alternatives(columns, h, b, check, reverse):
    vertices = capped(columns, h, b, check, reverse)
    distinct = {}
    for a in vertices:
        d = tuple(F(sh.dot(z, a[:-1]), b*a[-1]) for z in zip(*columns))
        distinct.setdefault(d, a)
    return {z:distinct[z] for z in sh.minimal(distinct)}, vertices


def prepare(columns, harms, b, check=lambda: None, reverse=False):
    full = {}
    for h in (harms[::-1] if reverse else harms):
        full[h] = alternatives(columns, h, b, check, reverse)
    groups = [full[h][0] for h in harms]
    vv = [full[h][1] for h in harms]
    return groups, dict(vertices=sum(map(len,vv)), frontier=sum(map(len,groups)),
                        product=prod(map(len,groups)), geometry=signature((columns,harms,vv)))


def solve(columns, harms, b, groups, mu, rows=32, check=lambda: None):
    """Use one guaranteed-margin column and one column per challenger."""
    assert 0 < mu <= 1 and b*mu <= 1 and len(harms)+1 <= rows
    assert (1,)*len(harms[0]) in columns and len(harms) == len(groups)
    assert len(set(harms)) == len(harms)
    H = tuple(map(max, zip(*harms)))
    base = (mu,)*len(H)
    assert max(H) == 1
    val, (u, t, selected), stats, log = sh.supremum([*groups,{base:None}], H, check)
    assert t and b <= val <= 1/mu and min(u) >= 0 and sh.dot(H,u) == val*t
    assert len(selected) == len(groups)+1 and selected[-1] == base
    lifts = []
    for d, group, h in zip(selected, groups, harms):
        a = group[d]
        assert min(a) >= 0 and a[-1] > 0 and sum(a[:-1]) <= a[-1]*b
        assert all(sh.dot(row,a[:-1]) == weight*a[-1]*b
                   for weight,row in zip(d,zip(*columns)))
        assert all(v*b >= z for v,z in zip(d,h)) and sh.dot(d,u) <= t
        lifts.append(a)
    # Repeat the margin column. Duplicating a point leaves the hull unchanged.
    bank = (*selected,*(base,)*(rows-len(selected)))
    assert len(bank) == rows
    def price(h):
        v, _, _, cert = sh.price(bank, h)
        assert v is not None
        return v, cert
    fixed, proof_f = price(H)
    assert fixed == val
    inverse, proof_m = price((1,)*len(H))
    actual = 1/inverse
    assert actual >= mu
    prices = [price(h) for h in harms]
    adaptive = max(v for v,_ in prices)
    assert 1 <= adaptive <= b
    theta, low, high = F(1,1+b), 1/(1+fixed), 1/(1+adaptive)
    assert mu/(1+mu) <= low <= theta <= high <= F(1,2)
    if mu*b == 1:
        assert fixed == b and low == theta
    evidence = (u,t,tuple(lifts),proof_f,proof_m,tuple(prices))
    output = dict(mu=str(mu), b=b, theta=str(theta), low=str(low), gap=str(theta-low),
                  high_witness=str(high), margin_witness=str(actual), price_f=str(fixed),
                  price_a=str(adaptive), positive=int(theta>low),
                  tenth=int(theta-low>=F(1,10)), full=int(low == mu/(1+mu)),
                  nodes=stats[0],cut=stats[1],branched=stats[2],search=log,
                  support=sum(v>0 for v in u), witness=signature(evidence))
    return output, evidence
