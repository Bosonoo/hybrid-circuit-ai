"""Check GAPCURVE from the coded words and integer tables.

Uses no solver and no code from the optimization. Clip a bounded simplex of
scaled old coefficients with one slack. The generator instead uses a sliced
homogenized cone with an artificial coordinate in the unscaled variables.
The two constructions must give the same intervals and needed projections.
"""
from fractions import Fraction as F
from pathlib import Path
from math import gcd,isqrt
from itertools import combinations
from collections import defaultdict
import csv
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from rowbudget_proof import words,arrays,records


def decode(s):
    assert s.startswith("v")
    return tuple(map(int,s[1:].split("."))) if len(s)>1 else ()


def edge_pairs(masks):
    # Common active inequalities define an edge exactly when both
    # endpoints are the only vertices in that face.
    n = len(masks)
    all_ids = (1<<n)-1
    members = [0]*max(map(int.bit_length,masks))
    for i,m in enumerate(masks):
        while m:
            bit = m&-m
            members[bit.bit_length()-1] |= 1<<i
            m ^= bit

    def adjacent(i,j):
        common = masks[i]&masks[j]
        left = all_ids ^ (1<<i) ^ (1<<j)
        while common and left:
            bit = common&-common
            left &= members[bit.bit_length()-1]
            common ^= bit
        return not left
    return adjacent


def dot(c,d):
    return sum(x*y for x,y in zip(c,d,strict=True))


def simplex(cols,h):
    """Vertices and varying edges of {y,s >= 0, sum y + s <= 4, Cy >= h}."""
    assert max(h)==1
    dim = len(cols)+1
    # Homogeneous integers with last value the denominator.
    whole = (1<<(dim+1))-1
    corners = {tuple(4*int(i==j) for j in range(dim))+(1,):whole^(1<<i)
               for i in range(dim+1)}
    lines = {(*r,0,-x) for r,x in zip(zip(*cols),h)}
    # Keep a coefficientwise smallest set of inequalities on the orthant.
    lines = sorted(r for r in lines if min(r)<0 and
                   not any(s!=r and all(x<=y for x,y in zip(s,r)) for s in lines))
    for k,cut in enumerate(lines,dim+1):
        v,m = list(corners),list(corners.values())
        score = [dot(cut,u) for u in v]
        if min(score)>=0:
            continue
        adjacent = edge_pairs(m)
        new = {a:m[i] | ((1<<k) if not score[i] else 0)
               for i,a in enumerate(v) if score[i]>=0}
        for i,left in enumerate(score):
            if left<=0:
                continue
            for j,right in enumerate(score):
                if right<0 and adjacent(i,j):
                    a = tuple(left*y-right*x for x,y in zip(v[i],v[j]))
                    g = gcd(*a)
                    u = tuple(x//g for x in a)
                    assert dot(u,cut)==0 and u not in new
                    new[u]=(m[i]&m[j]) | (1<<k)
        corners = new
    adjacent = edge_pairs(list(corners.values()))
    points = []
    for v in corners:
        mass = sum(v[:-1])
        t = F(v[-1],mass)
        d = tuple(F(dot(r,v[:-2]),mass) for r in zip(*cols))
        assert 0 < v[-1] <= mass <= 4*v[-1] and min(v)>=0
        assert all(a>=t*x for a,x in zip(d,h))
        points.append((t,d))
    edges = [tuple(sorted((points[i],points[j]))) for i,j in combinations(range(len(points)),2)
             if points[i][0]!=points[j][0] and adjacent(i,j)]
    return points,edges


def segment(edge,l,r):
    (t,u),(s,v)=edge
    def at(q):
        if q==t or q==s:
            return u if q==t else v
        return tuple(x+(y-x)*(q-t)/(s-t) for x,y in zip(u,v))
    return at(l)+at(r)


def options(edges,l,r):
    candidates = {segment(e,l,r) for e in edges if e[0][0]<=l and e[1][0]>=r}
    assert candidates
    # Independent pairwise check, no sorting by aggregate cost.
    return sorted(x for x in candidates
                  if not any(y!=x and all(u<=v for u,v in zip(y,x))
                             for y in candidates))


def setup(row):
    i = int(row["idx"])
    assert (int(row["pair"]),int(row["role"])) == divmod(i,3)
    a,b,c = (int(row[k]) for k in ("a","b","c"))
    l = F(row["begin"])
    if i==35:
        assert (a,b,c,l)==(0,1,0,F(1,4))
        assert int(row["radical"])==int(row["lower_ppt"])==int(row["upper_ppt"])==0
    else:
        assert ((a,b,c,l)==(3,-1,1,F(1,2)) or
                (a in (2,3,4) and b==0 and c==a-1 and l==F(1,3)))
        d = (c-4*b)**2+16*a
        assert int(row["radical"])==d and isqrt(d)**2<d
        n = 10**12
        def evaluate(z):
            g = F(int(row[z]),n)+F(1,5)
            t = g/(1-g)
            assert l<t<1
            return 4*(a*t*t+b*t)-1-c*t
        assert evaluate("lower_ppt")<0<evaluate("upper_ppt")
        assert int(row["lower_ppt"])+1==int(row["upper_ppt"])
    return i,a,b,c,l


def interval(a,b,c,l,r,H,opts,claims):
    """Check every possible branch and the three polynomial coefficients."""
    m = len(H)
    book = {decode(v["arm"]):v for v in claims}
    assert len(book)==len(claims)
    lower = [tuple(F(1,4) for _ in range(2*m))]
    lower.extend(tuple(min(r) for r in zip(*g)) for g in opts)

    def visit(path,used,points):
        row = book.pop(path)
        step = int(row["branch"])
        if step!=-1:
            assert 0<=step<len(opts) and step not in used and row["weights"]=="none"
            for k,t in enumerate(opts[step]):
                visit((*path,k),used|{step},points+[t])
            return
        weights = decode(row["weights"])
        assert len(weights)==2*len(points) and min(weights)>=0
        scale = sum(weights[::2])
        assert scale>0 and scale==sum(weights[1::2])
        def mix(t,i,k):
            return sum(w*d[i] for w,d in zip(weights[k::2],points) if w)*(1+c*t)
        for i,h in enumerate(H):
            assert mix(l,i,0)>=scale*h*l*(a*l+b)
            assert mix(r,i+m,1)>=scale*h*r*(a*r+b)
            assert mix(l,i+m,0)+mix(r,i,1)>=scale*h*(2*a*l*r+b*(l+r))
    visit((),set(),lower)
    assert not book


def demonstrate(a,b,c,l,r,H,j,k,opts,witness):
    assert 4*l*(a*l+b)<=1+c*l and 4*r*(a*r+b)>=1+c*r
    assert j!=k and min(j,k)>=0 and H[j]==H[k]==1
    assert len(opts)==len(witness)
    def load(t):
        return (2*t,1-t) if b==-1 else (1-t,a*t)
    for s,row in enumerate(witness):
        assert int(row["word"])==s
        index=int(row["segment"])
        assert 0<=index<len(opts[s])
        d=opts[s][index]
        for first,second,t in ((0,0,l),(len(H),len(H),r)):
            x,y=load(t)
            assert min(x,y)>=0 and x+y==1+c*t
            assert x*d[first+j]+y*d[second+k] <= a*t*t+b*t
        x,y=load(l)
        v,w=load(r)
        assert (x*d[len(H)+j]+y*d[len(H)+k]+v*d[j]+w*d[k]
                <=2*a*l*r+b*(l+r))


def groups(name):
    group=defaultdict(list)
    for r in records("gapcurve_"+name):
        group[int(r["idx"]),F(r["left"]),F(r["right"])].append(r)
    return group


def check():
    if not __debug__:
        raise RuntimeError("enable assertions")
    data=records("sourcehull_inputs")
    spans,paths,lower=map(groups,("spans","paths","lower"))
    n=m=leaves=0
    ids=[]
    for row in records("gapcurve_extrema"):
        i,a,b,c,left=setup(row)
        ids.append(i)
        raw=data[i]
        assert (int(raw["pair"]),int(raw["role"]))==divmod(i,3)
        cols,hs=arrays(*words(raw))
        H=tuple(map(max,zip(*hs)))
        parts=[simplex(cols,h) for h in hs]
        assert sum(len(u) for u,v in parts)==int(row["vertices"])
        assert sum(len(v) for u,v in parts)==int(row["edges"])
        knots=sorted({left,F(1)}|{t for vs,_ in parts for t,d in vs if t>left})
        assert len(knots)-1==int(row["spans"])
        count=steps=0
        for l,r in zip(knots,knots[1:]):
            key=(i,l,r)
            rec,=spans.pop(key)
            claims=paths.pop(key)
            available=[options(edges,l,r) for vs,edges in parts]
            assert decode(rec["front"])==tuple(map(len,available))
            assert len(claims)==int(rec["nodes"])
            ends=sum(int(v["branch"])==-1 for v in claims)
            assert int(rec["leaves"])==ends
            interval(a,b,c,l,r,H,available,claims)
            if l==left and i!=35:
                demonstrate(a,b,c,l,r,H,int(row["j"]),int(row["k"]),available,lower.pop(key))
            n+=1
            count+=ends
            steps+=len(claims)
        assert (steps,count)==(int(row["nodes"]),int(row["leaves"]))
        m+=steps
        leaves+=count
    assert ids==[5,34,35,107,141]
    assert not paths and not spans and not lower
    return n,m,leaves


if __name__=="__main__":
    print("Verified intervals, proof nodes, leaves",check())
