"""GAPWIRE. Enclose the actual winners in the two timing experiments.

All activation steps are integer operations. The model loader uses PyTorch
only to verify the original fingerprints and extract the binary32 constants.
Only use trusted reconstructed synthetic weights outside the repository.
"""
import argparse
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import json
import shutil
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
from masswire_bound import (S, ONE, ZERO, Interval, affine, blend, mul, plus,
                            ratio, sub, times, up)
from pairwire import table
import weighwire_grade as public

# One integer octet and 20 fractional octets. The extra 32 binary digits
# exceed the log2 error allowance for all table entries and their products.
assert S==2**160
BITS=192
P=1<<BITS
MAX=12*10**6


def powers(k):
    """Return lower bounds scaled by P on exp(-j/256**k), j=0..255."""
    assert 0<=k<=20
    q=Fraction(1)
    f=q
    for j in range(1,56):
        q/=-j*(1<<(8*k))
        f+=q
    # Last term is negative in an alternating series with decreasing terms.
    step=int(f*P)
    assert 0<step<P and abs(q*P)<56
    data=[P]
    for _ in range(255):
        data.append(data[-1]*step>>BITS)
    return data


LADDER=[powers(k)for k in range(21)]


def sigmoid(x):
    lo,hi=x
    mid=(lo+hi)//2
    a=abs(mid)
    if not a and lo==hi:return S//2,S//2
    if a>=160*S:
        v=S
    else:
        # exp(-a/S) is above this value by at most 21*766/P.
        b=P
        for j,f in zip(a.to_bytes(21,"big"),LADDER):
            b=b*f[j]>>BITS
        v=(S*P)//(P+b)
    if mid<0:v=S-v
    # derivative <=1/4 on R. Account for the grid error of the midpoint.
    radius=1+((hi-mid+3)>>2)
    return max(0,v-radius),min(S,v+radius)


def tanh(x):
    return sub(times(sigmoid(times(x,2)),2),ONE)


class Gap(Interval):
    def __init__(self,model):
        super().__init__(model)
        self.cell=lru_cache(maxsize=18000)(self.fresh)
        self.patterns={}

    def fresh(self,p,m,h,signal):
        if signal not in self.patterns:
            weights,bias=self.front
            # Preserve each row's exact affine sum. The six signals are
            # integers 0 or 1, so their contribution is on the bias grid.
            w=[r[:3]for r in weights]
            d=[v+sum(t for t,z in zip(r[3:],signal,strict=True)if z)
               for r,v in zip(weights,bias,strict=True)]
            self.patterns[signal]=w,d
        g=[tanh(x)for x in affine(*self.patterns[signal],[p,m,h])]
        x,y,z=affine(*self.last,g)
        if self.rc:
            level=sigmoid(sub(y,times(mul(h,sigmoid(z)),2)))
            return blend(p,level,sigmoid(x))
        a,b,c=affine(*self.back,[sub(times(p,2),ONE)])
        r=sigmoid(plus(x,a))
        u=sigmoid(plus(y,b))
        value=ratio(plus(ONE,tanh(plus(z,mul(c,r)))),2)
        return blend(value,p,u)


def signals(t):
    views=[]
    for k in range(3):
        if k==0:
            row=tuple((j==0,0,1,0,0,0)for j in range(6))
        else:
            pair=(t["a"],t["b"])if k==1 else (t["c"],t["d"])
            real=t["real"]if k==1 else t["second"]
            row=tuple((0,j in pair,0,real,1-real,0)for j in range(6))
        views.extend((row,row,row,((0,0,0,0,0,1),)*6))
    return tuple(views)


def schedules(n,mask=0,profile=None):
    assert 6<=n<=24 and 0<=mask<=4095
    out=[]
    for t in range(12):
        if t==5 and profile is not None:
            j=profile
            assert 0<=j<=10 and mask==0
            a,b=(j,j)if j<=8 else (8,0)if j==9 else (0,8)
            d=48*n
            x=48+(n-6)*a
            y=48+(n-6)*b
        else:
            d=6 if (mask>>t)&1 else n
            x=y=1
        assert d>=x+4*y
        out.append((x,y,d-x-4*y,d))
    return tuple(out)


def mix(row,weights):
    a,b,c,d=weights
    l=a*row[0][0]+b*sum(x for x,y in row[1:5])+c*row[5][0]
    h=a*row[0][1]+b*sum(y for x,y in row[1:5])+c*row[5][1]
    return l//d,up(h,d)


def classify(row,n):
    """Return a letter, certified slack and maximal site-interval width.

    Largest feasible rival gap for i is bounded by upper_i - max lower_j.
    Ties include equality. An additional background copy can preclude a
    strict winner at site 5, whose letter is f at a six-site roster.
    """
    r=row+row[5:] if n>6 else row
    w=max(b-a for a,b in row)
    worst=0
    top=-2*S
    for k,(lo,hi)in enumerate(r):
        others=r[:k]+r[k+1:]
        lower=lo-max(t[1]for t in others)
        if lower*MAX>S:
            assert k<6
            return "abcdef"[k],lower*MAX-S,w
        top=max(top,hi-max(t[0]for t in others))
    if top*MAX<=S:return "x",S-top*MAX,w
    return "u",worst,w


def run_one(net,n,control,view):
    p=(ZERO,)*6
    h=ZERO
    tests=[]
    for t in range(12):
        m=mix(p,control[t])
        p=tuple(net.cell(a,m,h,u)for a,u in zip(p,view[t],strict=True))
        h=ratio(plus(h,times(m,9)),10)
        if t%4==3:tests.append(classify(p,n))
    return tests


def program(net,k,n,z,record,runs,rev):
    d=schedules(n,profile=z)if k=="levels"else schedules(n,z)
    raw=public.g.decode(record)
    events={}
    for j in (range(35,-1,-1)if rev else range(36)):
        events[j]=run_one(net,n,d,runs[j])
    verified=[]
    slack=[]
    spread=[]
    unknown=0
    errors=0
    for j in range(36):
        for a,(answer,bound,width)in enumerate(events[j]):
            verified.append(answer)
            if answer=="u":unknown+=1
            elif answer!=raw[j][a]:errors+=1
            slack.append(bound)
            spread.append(width)
    assert len(verified)==108 and min(slack)>=0
    return dict(group=k,n=n,mask=z,unknown=unknown,errors=errors,
                slack=min(slack)*10**9//S,spread=up(max(spread)*10**21,S),
                votes="".join(verified))


def load(old):
    # Use the original draw order for independent bundles of 36 cases.
    return {"base":public.load("ordinary",("n","mask"),old),
            "switch":public.load("intervention"if old else "timing",("n","mask"),old),
            **({}if old else {"levels":public.load("profiles",("n","mask"))})}


def traversal(net,data,tag,runs,rev):
    seq=[]
    for name,x in data.items():
        for (n,z),record in x[tag].items():
            seq.append((name,n,z,record))
    assert len(seq)==19+len(set(n for k,n,z,r in seq if k=="switch"))*(24+(11 if "levels"in data else 0))
    outcome=[program(net,*item,runs,rev)for item in sorted(seq,reverse=rev)]
    return sorted(outcome,key=lambda t:(t["group"],t["n"],t["mask"]))


def seal(records):
    return sha256(json.dumps(records,sort_keys=True,separators=(",",":")).encode("ascii")).hexdigest()


def summary(i,a,out):
    return [dict(seed=i,arm=a,group=name,sets=len(q),unknown=sum(x["unknown"]for x in q),
                 errors=sum(x["errors"]for x in q),slack=min(x["slack"]for x in q),
                 spread=max(x["spread"]for x in q),seal=seal(q))
            for name in sorted(set(r["group"]for r in out))if (q:=[x for x in out if x["group"]==name])]


def main(args):
    import midwire_fit as older
    import weighwire_fit as latest
    start=time.monotonic()
    older.previous.setup()
    old=args.study=="previous"
    protocol=older if old else latest
    root=protocol.root(args.work)
    # Verify all the fit and repeat receipts before opening any scores.
    plans=protocol.PLANS
    if args.block:
        plans=plans[24*(args.block-1):24*args.block]
    assert len(plans)==24
    for i,a in plans:
        receipt=protocol.receipt(root,i,a)
        assert receipt==json.loads(protocol.target(root,i,a,"again.json").read_bytes())
    data=load(old)
    fingerprints=public.load("fits",old=old)
    views=tuple(signals(t)for t in public.t.make())
    outcomes=[]
    totals=[]
    for i,a in (plans[::-1]if args.reverse else plans):
        if time.monotonic()-start>=4*3600 or shutil.disk_usage(root).free<17*2**30:
            raise RuntimeError("local limit")
        net=protocol.read(root,i,a)
        assert protocol.receipt(root,i,a)["fit"]["final"]==fingerprints[i,a][()]["final"]
        runner=Gap(net)
        q=traversal(runner,data,(i,a),views,args.reverse)
        out=summary(i,a,q)
        totals.extend(out)
        outcomes.extend(dict(seed=i,arm=a,**v)for v in q)
        runner.cell.cache_clear()
        print(i,a,len(q),sum(r["errors"]for r in out),sum(r["unknown"]for r in out),
              min(r["slack"]for r in out),round(time.monotonic()-start,3),flush=True)
    key="gap_"+("early"if old else str(args.block))
    ordered=lambda q:sorted(q,key=lambda t:(t["seed"],t["arm"],t["group"],t.get("n",0),t.get("mask",0)))
    records=ordered(outcomes)
    assert len(records)<=24*(19+3*35)
    table(key+"_programs",records,args.write)
    table(key+"_summary",ordered(totals),args.write)
    assert not any(r["unknown"] or r["errors"]for r in totals)
    assert time.monotonic()-start<4*3600


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work",type=Path)
    parser.add_argument("study",choices=("previous","new"))
    parser.add_argument("--block",type=int,choices=(1,2,3))
    parser.add_argument("--reverse",action="store_true")
    parser.add_argument("--write",action="store_true")
    args=parser.parse_args()
    if not __debug__ or (args.study=="previous")!=(args.block is None):
        parser.error("use enabled assertions, --block required for new study only")
    main(args)
