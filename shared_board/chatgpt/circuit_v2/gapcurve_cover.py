"""Explore exact univariate upper and lower certificates for GAPCURVE.

This is a post-result analysis on the five intervals left open by LOSSPACK.
The formulae were inferred from sample linear programs. A passing certificate
must cover all old hull mixtures and all levels, without interpolation error.
"""
from fractions import Fraction as F
from itertools import combinations
from math import lcm
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from gapcurve import family,study,sh,FLOOR,OPEN


def law(i):
    # Target reciprocal price P(t)/Q(t), P(t)=a*t*t+b*t, Q(t)=1+c*t.
    # The last two indices select the support of a lower witness.
    return {5:(3,-1,1,F(1,2),15,35),
            34:(4,0,3,F(1,3),16,28),
            35:(0,1,0,F(1,4),-1,-1),
            107:(2,0,1,F(1,3),3,26),
            141:(3,0,2,F(1,3),3,19)}[i]


def edge_list(vertices,h):
    # The whole joint polytope is bounded. Its vertices a,t record the
    # nonnegative old coefficients, t*h<=Ca, t>=1/4, sum a<=1.
    # Faces are identified by common active rows of exactly those inequalities.
    bits = []
    for t,d,y in vertices:
        active = [x==0 for x in y[:-1]]+[sum(y[:-1])==y[-1],t==FLOOR]
        active.extend(x==t*r for x,r in zip(d,h))
        bits.append(sum(1 << j for j,z in enumerate(active) if z))
    edges = []
    for i,j in combinations(range(len(vertices)),2):
        if vertices[i][0]==vertices[j][0]:
            continue
        common = bits[i]&bits[j]
        if common.bit_count()<len(vertices[i][2])-1:
            continue
        if any((b&common)==common for k,b in enumerate(bits) if k!=i and k!=j):
            continue
        lo,hi=(i,j) if vertices[i][0]<vertices[j][0] else (j,i)
        edges.append((lo,hi))
    return edges


def columns_on(vertices,edges,l,r):
    # Slice vertices are crossings with edges. Every t between adjacent
    # knots uses the same crossing edges. Endpoint images extend by continuity.
    choices = {}
    for i,j in edges:
        u,b,_ = vertices[i]
        v,c,_ = vertices[j]
        if u<=l and r<=v:
            def at(t):
                if t==u or t==v:
                    return (b if t==u else c)
                return tuple(((v-t)*x+(t-u)*y)/(v-u) for x,y in zip(b,c))
            choices.setdefault((*at(l),*at(r)),(i,j))
    assert choices and l<r
    return {z:choices[z] for z in sh.minimal(choices)}


def weight_system(i,H,l,r):
    # For each available point (d_l,d_r) choose two nonnegative weights
    # w_l,w_r summing to 1/2 separately across points. Interpolate the
    # vector of weights 2Q(l)w_l, 2Q(r)w_r affinely. Its total equals Q(t).
    # Demand nonnegative Bernstein coefficients in degree two for
    # sum_j weight_j(t) d_j(t) - P(t)H. The last two constraints fix masses.
    a,b,c = law(i)[:3]
    L,R = 1+c*l, 1+c*r
    need = [a*l*l+b*l,a*r*r+b*r,a*l*r+b*(l+r)/2]
    ref = tuple(y*x for y in need for x in H)+(1,1)
    scale = lcm(*(q.denominator for q in ref))
    target = tuple(int(z*scale) for z in ref)
    n = len(H)
    zero = (0,)*n

    def weights(u):
        d,e = u[:n],u[n:]
        assert len(e)==len(d)==n
        return (tuple(2*L*x for x in d)+zero+tuple(L*x for x in e)+(2,0),
                zero+tuple(2*R*x for x in e)+tuple(R*x for x in d)+(0,2))
    return weights,target,scale


def cover(i,H,l,r,options,check=lambda:None):
    weights,target,scale = weight_system(i,H,l,r)
    spare = (FLOOR,)*(2*len(H))
    fixed = [spare]+[tuple(map(min,zip(*g))) for g in options]
    cached = {d:weights(d) for d in {*fixed,*(d for g in options for d in g)}}
    nodes = []
    def visit(prefix):
        check()
        points = [*fixed,*(d for j,d in prefix)]
        matrix = [u for d in points for u in cached[d]]
        cost,x,t,proof = sh.price(matrix,target)
        assert cost is not None
        if cost<=scale:
            assert cost==scale
            nodes.append(("finish",prefix,proof))
            return True
        nz = [(k,a) for k,a in enumerate(x) if a]
        def excludes(d):
            return any(sum(a*side[k] for k,a in nz)>t for side in cached[d])
        bad = [(len(g),j) for j,g in enumerate(options) if all(excludes(d) for d in g)]
        if not bad:
            nodes.append(("open",prefix,proof))
            return False
        _,j = min(bad)
        assert j not in [k for k,d in prefix]
        nodes.append(("branch",prefix,j))
        for d in options[j]:
            if not visit(prefix+((j,d),)):
                return False
        return True
    success = visit(())
    return success,nodes


def lower(i,H,l,r,options):
    """Witness at P/Q=1/4. Bracket the root using only rational arithmetic.

    For each incoming harm choose an allowed edge on [l,r]. The
    unnormalized p has mass Q(t) on two active comparisons. Require
    p(t)'d(t)<=P(t) throughout, checked by three rational comparisons.
    """
    a,b,c,_,j,k = law(i)
    assert i!=35 and H[j]==H[k]==1 and j!=k
    assert 4*(a*l*l+b*l) <= 1+c*l and 4*(a*r*r+b*r) >= 1+c*r
    def loads(t):
        return (2*t,1-t) if i==5 else (1-t,(c+1)*t)
    def ok(d):
        u,v=d[:len(H)],d[len(H):]
        def coeff(x,y,z,w):
            h1,h2=loads(x)
            h3,h4=loads(y)
            return (2*a*x*y+b*(x+y) >= h1*w[j]+h2*w[k]+h3*z[j]+h4*z[k])
        return coeff(l,l,u,u) and coeff(r,r,v,v) and coeff(l,r,u,v)
    return [next((d for d in g if ok(d)),None) for g in options]


def probe():
    study.setup()
    for i,(cols,hs),prior in study.cases():
        if i not in OPEN:
            continue
        H = tuple(map(max,zip(*hs)))
        low = law(i)[3]
        all_v = [family(cols,h) for h in hs]
        edges = [edge_list(g,h) for g,h in zip(all_v,hs)]
        knots = sorted({low,F(1)}|{u for g in all_v for u,_,_ in g if u>low})
        print(i,knots,sum(map(len,edges)),flush=True)
        for l,r in zip(knots,knots[1:]):
            opts = [columns_on(g,e,l,r) for g,e in zip(all_v,edges)]
            ok,trace=cover(i,H,l,r,opts)
            jobs = [(len(prefix),j) for tag,prefix,j in trace if tag=="branch"]
            begins = [tuple(abs(n) for n in data[1]) for tag,prefix,data in trace if tag=="finish"]
            lowerfail = [] if l!=low or i==35 else [j for j,d in enumerate(lower(i,H,l,r,opts)) if d is None]
            print(i,l,r,ok,len(trace),jobs,"lower misses",lowerfail,flush=True)
            seen = sorted({tuple(k//2 for k in range(0,len(v),2) if v[k] or v[k+1]) for v in begins})
            print(seen,flush=True)


if __name__=="__main__":
    probe()
