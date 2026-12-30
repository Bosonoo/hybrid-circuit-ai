"""LOSSPACK. Certify a maximum over the continuum of adaptive levels.

Column conventions agree with SOURCEHULL and BUDGETREAD. All prices, supporting
directions, upper bounds, witnesses and comparisons are rational. A failed
sufficient certificate leaves an interval. It never proves nonattainment.
"""
from fractions import Fraction as F
from hashlib import sha256
from math import lcm, prod
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sourcehull as sh


def digest(obj):
    return sha256(repr(obj).encode('ascii')).hexdigest()


def losses(columns):
    # Target deposit is the zero-loss default. Allow the empty row too.
    w = len(columns[0])
    assert (1,)*w in columns
    return tuple(dict.fromkeys(tuple(1-i for i in c)
                               for c in (*columns, (0,)*w) if min(c)<1))


def pack(loss, h, check=lambda: None, reverse=False):
    """All undominated Lz with z>=0, (Lz)_i<=1 on the +1 entries of h.

    None flags an unbounded packing. Exclude only from the relaxation,
    never from the feasibility checks or the original adaptive price.
    """
    hot = tuple(i for i,s in enumerate(h) if s == 1)
    if any(not any(col[i] for i in hot) for col in loss):
        return None
    system = tuple(tuple(-col[i] for i in hot) for col in loss)
    vs = sh.vertices((*system, (1,)*len(hot)), (-1,)*len(hot), check, reverse)
    feasible = [(*v[:-2], v[-1]) for v in vs if v[-2] == 0]
    assert feasible
    seen = {}
    for z in feasible:
        d = tuple(-F(sh.dot(row,z[:-1]),z[-1]) for row in zip(*loss))
        assert min(d[i] for i in hot) >= -1
        seen.setdefault(d,z)
    # sh.minimal works on the negative of every loss vector.
    choice = {tuple(-x for x in c):seen[c] for c in sh.minimal(seen)}
    return choice, len(feasible)


def geometry(columns, harms, check=lambda: None, reverse=False):
    L = losses(columns)
    all_opts = {h:pack(L,h,check,reverse)
                for h in (harms[::-1] if reverse else harms)}
    groups = [all_opts[h][0] for h in harms if all_opts[h] is not None]
    n = sum(all_opts[h][1] for h in harms if all_opts[h] is not None)
    if not groups:
        raise ValueError("no bounded harm packing")
    return groups, (n,sum(map(len,groups)),prod(map(len,groups)),digest(groups))


def envelope(groups, H, penalty=None, check=lambda: None):
    """Maximise min_h max_z p'Lz minus penalty*(1-p'H).

    With penalty=None restrict to coordinates with H_i=1. Shift and
    reflect each payoff into a positive cost for the exact LP solver.
    """
    active = [i for i,t in enumerate(H) if t == 1 or penalty is not None]
    assert active and max(H) == 1
    k = 0 if penalty is None else penalty
    M = max(2, 1+max(max(loss) for g in groups for loss in g))
    shifted = []
    for g in groups:
        costs = {}
        for loss,z in g.items():
            action = tuple((F(M)-loss[i]+k*(1-H[i]))/(M-1) for i in active)
            costs.setdefault(action,z)
        shifted.append({x:costs[x] for x in sh.minimal(costs)})
    # Unit loss (the empty column) is available and p may live on H_i=1.
    # At the optimum cost <=1. LP maximises reciprocal cost over p.
    val, (u,t,selected), stats, log = sh.supremum(shifted,(1,)*len(active),check)
    assert t and val >= 1 and sum(u)==val*t
    raw = [0]*len(H)
    for i,j in enumerate(active):
        raw[j] = F(u[i],sum(u))
    p = tuple(raw)
    r = sh.dot(p,H)
    a = min(max(sh.dot(p,l) for l in g) for g in groups)
    optimum = a-k*(1-r)
    assert sum(p) == 1 and optimum == M-(M-1)/val and optimum >= 1
    assert all(sh.dot(d,u)<=t for d in selected)
    return optimum, p, stats[0], log


def tangent(c, mu):
    """Maximum tolerated packing increase per unit loss of p'H."""
    return mu*(2*c-1+mu)**2/((1+mu)**2*(1-mu))


def gap(a, r, w):
    a,r,w = map(F,(a,r,w))
    assert a >= 1 and 0 <= r <= 1 and 0 < w <= 1
    return (a-1+w)/(2*a-1+w) - w/(w+r)


def upper(groups, H, c, mu, check=lambda: None):
    k = tangent(c,mu)
    value, p, count, audit = envelope(groups,H,k,check)
    assert value >= c
    # Concavity bounds F(a,r) by F(c,1)+partial_a F(c,1)*(value-c).
    bound = gap(c,1,mu)+(1-mu)*(value-c)/(2*c-1+mu)**2
    return min(F(1,2)-mu/(1+mu),bound),value,p,count,audit


def solve_row(columns, h, p, mu):
    """Least b with an old hull point d>=h/b and p'd<=mu.

    Primal min b = sum a + s subject to Ca>=h, mu*b>=p'Ca, a>=0,s>=0.
    One extra inequality and one slack column put it in price form.
    """
    augmented = tuple((*c,mu-sh.dot(p,c)) for c in columns)+((0,)*len(h)+(mu,),)
    demand = (*h,0)
    val,_,_,cert = sh.price(augmented,demand)
    assert val is not None
    _,v,t = cert
    scale = lcm(*(u.denominator for col in augmented for u in col))
    a = tuple(F(scale*z,t) for z in v)
    assert sum(a)==val
    raw = tuple(sh.dot(r,a[:-1]) for r in zip(*columns))
    assert all(x>=y for x,y in zip(raw,h)) and sh.dot(p,raw)<=mu*val
    return val,a[:-1],raw,cert


def witness(columns, harms, p, mu, rows=32):
    """Best adaptive level at a given p witnessing a full static price.

    This LP also handles harms whose relaxed packing was unbounded.
    """
    H = tuple(map(max,zip(*harms)))
    assert 0 < mu < 1 and sum(p)==sh.dot(p,H)==1 and min(p)>=0
    assert len(harms)+1<=rows
    solves = [solve_row(columns,h,p,mu) for h in harms]
    b = max(z[0] for z in solves)
    assert 1 <= b <= 1/mu
    bank = []
    for h,(_,a,raw,cert) in zip(harms,solves):
        d = tuple(x/b for x in raw)
        assert min(a)>=0 and sum(a)<=b and sh.dot(d,p)<=mu
        assert all(b*x>=y for x,y in zip(d,h))
        bank.append(d)
    bank += [(mu,)*len(H)]*(rows-len(bank))
    # Recompute actual levels and margin without fixing a direction.
    measured = [sh.price(bank,h) for h in (H,(1,)*len(H),*harms)]
    assert measured[0][0]==measured[1][0]==1/mu
    assert max(v[0] for v in measured[2:]) == b
    return 1/(1+b)-mu/(1+mu), b, digest((p,solves,measured))


def bounds(columns,harms,mus=(F(1,4),F(1,2)),check=lambda: None,reverse=False):
    H = tuple(map(max,zip(*harms)))
    groups, stats = geometry(columns,harms,check,reverse)
    c, p, n, proof = envelope(groups,H,None,check)
    assert c >= 1
    result = []
    for mu in mus:
        hi,value,_,nodes,log = upper(groups,H,c,mu,check)
        low,b,mark = witness(columns,harms,p,mu)
        assert 0 <= low <= gap(c,1,mu) <= hi
        assert 1-1/b >= (1-mu)/c
        result.append(dict(mu=mu, bounded=len(groups), vertices=stats[0],
                           alternatives=stats[1], product=stats[2], geometry=stats[3],
                           c=c, support=sum(i>0 for i in p), search=n, proof=proof,
                           k=tangent(c,mu), tilted=value, tangent_nodes=nodes, log=log,
                           b=b, construction=mark, low=low, high=hi,
                           equal=int(low==hi), attainable=int(low==gap(c,1,mu)),
                           sharp=int(value==c)))
    return result,p
