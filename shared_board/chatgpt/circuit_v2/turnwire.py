"""TURNWIRE. Uniform decision bands for exceptional fitted lane histories."""
from decimal import Decimal as D
from fractions import Fraction as F
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
import tideway_slope as slope
import pinwire_reference as ref
import pinwire_certify as cfg
from pinwire_finite import cues
from turnwire_grade import inputs, states, codes
from pairwire import table


def arguments(net,r,j):
    raw,_=cues(r,[j],2*r+3)
    return tuple(tuple(tuple(slope.U if b else slope.Z for b in row) for row in u)
                 for u in raw[:,0].tolist())


def bounds(trajectory,net,r,a,b):
    box=slope.Box(a,b)
    y=box.steps(net,trajectory)[-1]
    return box.trim(slope.factor(slope.sub(y[2*r],y[2*r+1]),12))[0]


def cover(opt,tag,learner,r,j,e):
    net=slope.v.Interval(learner)
    plan=arguments(net,r,j)
    seed=tag["seed"]
    arm=tag["arm"]
    hi=2**e
    assert hi>1536
    lo=1536
    sections=[]
    while hi>lo:
        stop=min(2*lo,hi)
        sections.append((lo,stop-1))
        lo=stop
    todo=sections if opt.reverse else sections[::-1]
    seen=0
    rows=[]
    while todo:
        if seen%30==0:cfg.guard(opt,3600)
        a,b=todo.pop()
        if seen>=8000:
            low,high=-12*slope.S,12*slope.S
        else:
            low,high=bounds(plan,net,r,a,b)
            seen+=1
        code=states(low,high)
        if code=="u" and seen<8000 and a<b:
            mid=(a+b)//2
            o=[(a,mid),(mid+1,b)]
            todo.extend(o if opt.reverse else o[::-1])
            continue
        rows.append(dict(seed=seed,arm=arm,r=r,j=j,a=a,b=b,kind=code,
                         low=low,high=high))
    rows.sort(key=lambda p:p["a"])
    return rows,seen


def walk(opt,method=cover,prefix="turn_"):
    assert opt.group=="rep"
    selectors=inputs()
    keep=[]
    probes=[]
    samples=[]
    for tag,net in cfg.models(opt):
        who=tag["seed"],tag["arm"]
        if who not in selectors:continue
        r,e,side=selectors[who]
        checks={1536,2**e}
        index={}
        for j in sorted(range(2**r),reverse=opt.reverse):
            rows,visits=method(opt,tag,net,r,j,e)
            keep.extend(rows)
            probes.append(dict(**tag,r=r,j=j,visits=visits,
                               undecided=sum(o["kind"]=="u" for o in rows)))
            checks.update(z for m,n in zip(rows,rows[1:]) if m["kind"]!=n["kind"]
                          for z in (m["b"],n["a"]))
            index[j]=rows
            print(tag,r,j,visits,len(rows),round(time.monotonic()-cfg.old.START,3),flush=True)
        for n in sorted(checks,reverse=opt.reverse):
            cfg.guard(opt,3600)
            data,_=ref.audit(net,r,n,opt.reverse)
            for j,(v,) in data.items():
                h=next((z for z in index[j] if z["a"]<=n<=z["b"]),None)
                if h:
                    assert h["low"]<=F(v)*slope.S<=h["high"], (j,n,v,h)
                    assert codes(v)==h["kind"] or h["kind"]=="u"
                else:
                    assert n==2**e and v*side>D("0.000001")
                samples.append(dict(**tag,r=r,j=j,n=n,raw=format(v,".30e")))
    for name,items in (("leaves",keep),("visits",probes),("audit",samples)):
        items.sort(key=lambda z:(z["seed"],z["arm"],z["r"],z["j"],z.get("a",z.get("n"))))
        table(prefix+name,items,opt.write)
    cfg.guard(opt,3600)
    print("done",len(keep),len(samples),round(time.monotonic()-cfg.old.START,3))


if __name__=="__main__":
    if not __debug__:raise RuntimeError("Enable assertions")
    walk(cfg.parse(__doc__))
