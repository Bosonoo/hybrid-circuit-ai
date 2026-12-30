"""TIDEWAY supplementary calculation. Correlated centers and interval slopes.

In a box [l,h] for x = 1/n, center c, let d=x-c. For a scalar f, store
range(f), f(c) and (f(x)-f(c))/d as intervals, all outward rounded. Each
variable is a function of the same x. The exact score comparison remains the
one used in tideway.py. There is no learned or supplied size input.
"""

from decimal import localcontext
from pathlib import Path
import hashlib
import json
import math
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
import masswire_bound as v
import tideway as original
import tideway_grade as public
from pinwire_certify import guard,models,parse,old,library
from pinwire_reference import model_weights

S = v.S
Z = v.ZERO
U = v.ONE


def both(a,b):
    lo = max(a[0],b[0])
    hi = min(a[1],b[1])
    assert lo<=hi
    return (lo,hi)


def base(a):
    return (a,a,Z)


def factor(a,q):
    return tuple(v.times(r,q) for r in a)


def scale(a,q):
    return tuple(v.ratio(r,q) for r in a)


def add(a,b):
    return tuple(v.plus(j,k) for j,k in zip(a,b,strict=True))


def sub(a,b):
    return tuple(v.sub(j,k) for j,k in zip(a,b,strict=True))


def fourth(p):
    """Enclosure of p(1-p) for p in a dyadic interval in [0,1]."""
    a,b=p
    assert 0<=a<=b<=S
    x,y=a*(S-a),b*(S-b)
    upper=S//4 if 2*a<=S<=2*b else v.up(max(x,y),S)
    return min(x,y)//S,upper


class Box:
    def __init__(self,lo,hi):
        assert lo>=6 and (hi==0 or hi>=lo)
        left = S//hi if hi else 0
        right = v.up(S,lo)
        c = (left+right)//2
        self.delta = (left-c,right-c)
        self.x = ((left,right),(c,c),U)

    def trim(self,t):
        whole,center,slope=t
        enclosure=v.plus(center,v.mul(self.delta,slope))
        whole=both(whole,enclosure)
        # Center is in the enlarged dyadic box.
        return whole,both(center,whole),slope

    def mul(self,a,b):
        x,u,l=a
        y,w,m=b
        # (xy-uw) = ((x-u)(y+w)+(x+u)(y-w))/2, exactly.
        slope=v.ratio(v.plus(v.mul(l,v.plus(y,w)),v.mul(m,v.plus(x,u))),2)
        return self.trim((v.mul(x,y),v.mul(u,w),slope))

    def sig(self,p):
        score=v.sig(p[0])
        # p[0] also encloses the interval from p(c) to each p(x).
        return self.trim((score,v.sig(p[1]),v.mul(p[2],fourth(score))))

    def tanh(self,p):
        return sub(factor(self.sig(factor(p,2)),2),base(U))

    def layer(self,layer,inputs):
        w,b=layer
        vals=[v.affine(w,b if k<2 else [0]*len(b),[t[k] for t in inputs])
              for k in range(3)]
        return [self.trim(item) for item in zip(*vals,strict=True)]

    def blend(self,a,b,g):
        out=add(a,self.mul(g,sub(b,a)))
        return self.trim((both(out[0],v.blend(a[0],b[0],g[0])),
                          both(out[1],v.blend(a[1],b[1],g[1])),out[2]))

    def cell(self,net,p,m,h,u):
        h0=[self.tanh(a) for a in self.layer(net.front,[p,m,h,*map(base,u)])]
        x,y,z=self.layer(net.last,h0)
        if net.rc:
            goal=self.sig(self.trim(sub(y,factor(self.mul(h,self.sig(z)),2))))
            return self.blend(p,goal,self.sig(x))
        a,b,c=self.layer(net.back,[sub(factor(p,2),base(U))])
        reset=self.sig(self.trim(add(x,a)))
        hold=self.sig(self.trim(add(y,b)))
        goal=scale(add(base(U),self.tanh(self.trim(add(z,self.mul(c,reset))))),2)
        return self.blend(goal,p,hold)

    def average(self,r):
        # Use direct products in x, including the common residual mass.
        z=base(Z)
        for a in r[:-1]:
            z=add(z,sub(a,r[-1]))
        m=self.trim(add(r[-1],self.mul(self.x,self.trim(z))))
        assert self.x[0][1]*(len(r)-1)<=S
        return (both(U01,m[0]),both(U01,m[1]),m[2])

    def steps(self,net,signals):
        r=(base(Z),)*len(signals[0])
        h=base(Z)
        panels=[]
        for j,step in enumerate(signals):
            m=self.average(r)
            parts={}
            s=[]
            for p,u in zip(r,step,strict=True):
                key=p,u
                if key not in parts:
                    parts[key]=self.cell(net,p,m,h,u)
                s.append(parts[key])
            h=self.trim(scale(add(h,factor(m,9)),10))
            r=tuple(s)
            if j%4==3:
                panels.append(r)
        return panels


U01=(0,S)


def classify(panel,truth,box):
    # Subtract before enclosing to retain correlations in a margin.
    rule=[]
    gaps=[]
    for row,k in zip(panel,truth,strict=True):
        scores=[box.trim(factor(sub(row[k],b),12))[0]
                for j,b in enumerate(row) if j!=k]
        low=min(t[0] for t in scores)
        high=min(t[1] for t in scores)
        assert low<=high
        if low*10**6>S:
            rule.append("1")
            gaps.append(low*original.SCALE//S)
        elif high*10**6<=S:
            rule.append("0")
            gaps.append(v.up(high*original.SCALE,S))
        else:
            rule.append("u")
            gaps.append(0)
    return "".join(rule),gaps


def certify(tag,index,item,net,w,rev,cfg):
    signals,truth=original.plan(item)
    queue=[(6,0)]
    out=[]
    covered=set()
    anchors=[6,7,96,8002,8003,18000,131072,None]
    probes=0
    while queue:
        if probes%24==0:
            check(cfg)
        lo,hi=queue.pop()
        active=probes<16000 and lo<2**65
        if active:
            probes+=1
            box=Box(lo,hi)
            panels=box.steps(net,signals)
            rule,gaps=classify(panels,truth,box)
        else:
            rule,gaps="uuu",[0]*3
        if active and "u" in rule and lo!=hi:
            m=2*lo if hi==0 else (2*lo*hi)//(lo+hi)
            assert m>=lo and (not hi or m<hi)
            split=[(lo,m),(m+1,hi)]
            queue.extend(split if rev else split[::-1])
            continue
        if active:
            for n in anchors:
                if (n is None and not hi) or (n is not None and lo<=n and (not hi or n<=hi)):
                    reference=original.witness(w,item,n)
                    original.contain([[z[0] for z in q] for q in panels],reference)
                    for j,k in enumerate(truth):
                        val=12*(reference[j][k]-max(x for a,x in enumerate(reference[j]) if a!=k))
                        if rule[j]=="1":assert val*original.SCALE>=gaps[j]
                        if rule[j]=="0":assert val*original.SCALE<=gaps[j]
                    assert n not in covered
                    covered.add(n)
        out.append(dict(**tag,j=index,low=lo,high=hi,right=rule,
                        opening=gaps[0],first=gaps[1],last=gaps[2]))
    out.sort(key=lambda r:r["low"])
    return out,dict(**tag,j=index,probes=probes,leaves=len(out),checks=len(covered),
                    unknown=sum("u" in r["right"] for r in out),seal=seal(out))

def check(cfg,limit=3600):
    guard(cfg,limit)
    if sum(p.stat().st_size for p in library.BASE.glob("pairwire_tide*.csv"))>128*2**20:
        raise RuntimeError("128 MiB calculation limit")


def seal(rows):
    return hashlib.sha256(json.dumps(rows,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def same(left,right):
    """All overlapping known decisions agree, even on the infinite leaf."""
    p=q=0
    while p<len(left) and q<len(right):
        a,b=left[p],right[q]
        upper=a["high"] or math.inf
        other=b["high"] or math.inf
        assert max(a["low"],b["low"])<=min(upper,other)
        for i,j in zip(a["right"],b["right"],strict=True):
            assert i==j or i=="u" or j=="u", (a,b)
        p+=int(upper<=other)
        q+=int(other<=upper)
    assert p==len(left) and q==len(right)


def records(group):
    name="tide_"+group+"_"
    hard={key(c) for c in public.read(name+"cases") if int(c["unknown"])}
    plans=[(i,a) for i in (range(1,4) if group=="dev" else range(101,113))
           for a in public.ARMS]
    data=public.pieces(name,plans,{})
    return data, hard


def key(row):
    return int(row["seed"]),row["arm"],int(row["j"])


def store(name,rows,traces,write):
    if not rows:
        assert not traces
        return
    rows.sort(key=lambda r:(key(r),r["low"]))
    traces.sort(key=key)
    for k in range(0,len(rows),5000):
        library.table(name+"part_"+str(1+k//5000),rows[k:k+5000],write)
    library.table(name+"cases",traces,write)


def run(cfg,mirror=False):
    # The original method is repeated in reverse in mirror mode. For fully
    # resolved cases require bitwise agreement of the complete leaves. For
    # every partial case keep and check each walk in its own right.
    if mirror:assert cfg.reverse
    limit=14400 if mirror else 3600
    check(cfg,limit)
    data,hard=records(cfg.group)
    traces,rows=[],[]
    frames=original.pair.histories(6)
    with localcontext() as ctx:
        ctx.prec=78
        for tag,model in models(cfg):
            net=v.Interval(model)
            w=model_weights(model)
            for j in sorted(public.J,reverse=cfg.reverse):
                check(cfg,limit)
                pos=(tag["seed"],tag["arm"],j)
                if mirror:
                    q,s=original.certify(tag,j,frames[j],net,w,True)
                elif pos in hard:
                    q,s=certify(tag,j,frames[j],net,w,cfg.reverse,cfg)
                else:
                    continue
                if pos not in hard:
                    assert not s["unknown"] and q==data[pos]
                    continue
                same(q,data[pos])
                assert seal(q)==s["seal"]
                traces.append(s)
                rows.extend(q)
                print(s,round(time.monotonic()-old.START,3),flush=True)
    assert {key(t) for t in traces}==hard
    name="tide_"+cfg.group+("_mirror_" if mirror else "_slope_")
    store(name,rows,traces,cfg.write)
    check(cfg,limit)
    print(len(data),len(hard),len(rows),round(time.monotonic()-old.START,3),flush=True)


if __name__=="__main__":
    run(parse(__doc__))
