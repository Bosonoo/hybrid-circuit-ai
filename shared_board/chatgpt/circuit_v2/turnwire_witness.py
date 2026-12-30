"""TURNWIRE post hoc. Which site types strictly exceed the requested site?"""
from itertools import groupby
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import turnwire as c
import turnwire_model as z
from turnwire_grade import inputs, read
from turnwire_refine import D
import tideway_slope as s
from pairwire import table


def directions(row,target):
    # One row per distinct input record plus the common empty record.
    # No need to assume that two nonempty records have distinct scores.
    bounds=[]
    for i in range(len(row)):
        if i==target:continue
        gap=row[i]
        bounds.append('h' if gap[0]*10**6>z.S else 'l' if gap[1]*10**6< -z.S else 'u')
    return bounds


def inspect(tag,learner,r,j,e,records,back):
    records=sorted(records,key=lambda u:(int(u["a"]),int(u["order"])))
    unit=s.v.Interval(learner)
    plan=c.arguments(learner,r,j)
    target=2*r+j.bit_count()%2
    key=lambda u:(int(u["a"]),int(u["b"]))
    bins=[(ab,list(v)) for ab,v in groupby(records,key)]
    at=1536
    for (a,b),rows in bins:
        assert a==at<=b and [int(v["order"]) for v in rows]==list(range(D+1))
        at=b+1
    assert at==2**e
    for (a,b),rows in sorted(bins,reverse=back):
        panels=[]
        x=z.axis(a,b)
        final=z.formula(plan,unit,r,D,x,panels)
        assert final==tuple((int(t["low"]),int(t["high"]))for t in rows)
        last=panels[-1]
        l=[z.evaluate(z.times(z.sub(v,last[target]),12)) for v in last]
        yield result(tag,r,j,a,b,target,l),l
    box=s.Box(2**e,0)
    last=box.steps(unit,plan)[-1]
    l=[box.trim(s.factor(s.sub(v,last[target]),12))[0] for v in last]
    yield result(tag,r,j,2**e,0,target,l),l


def result(tag,r,j,a,b,target,l):
    assert len(l)==2*r+3 and l[target][0]<=0<=l[target][1]
    assert all(x<=y for x,y in l)
    if r==3:assert l[1-j%2][0]*1000>9*z.S
    mask=directions(l,target)
    mask.insert(target,"t")
    return dict(**tag,r=r,j=j,a=a,b=b,t=target,mask="".join(mask),
                bound=max(x for i,(x,_) in enumerate(l) if i!=target),
                empty_l=l[-1][0],empty_h=l[-1][1])


def run(opts):
    assert opts.group=="rep"
    selected=inputs()
    models=read("turnjet_models")
    computed=[]
    for tag,learner in c.cfg.models(opts):
        who=tag["seed"],tag["arm"]
        if who not in selected:continue
        r,e,_=selected[who]
        for j in sorted(range(1<<r),reverse=opts.reverse):
            c.cfg.guard(opts,3600)
            rows=[t for t in models if (int(t["seed"]),t["arm"],int(t["j"]))==(*who,j)]
            computed.extend(inspect(tag,learner,r,j,e,rows,opts.reverse))
    computed.sort(key=lambda row:tuple(row[0][s] for s in ("seed","j","a")))
    ans=[v[0] for v in computed]
    raw=[dict(**{k:t[k]for k in ("seed","arm","r","j","a","b")},i=i,lo=lo,hi=hi)
         for t,cols in computed for i,(lo,hi) in enumerate(cols) if i!=t["t"]]
    for t in ans:
        if t["r"]==1:
            assert t["mask"][-1]=="h" and t["empty_l"]*100>392*z.S
        else:
            assert t["r"]==3 and t["mask"][1-t["j"]%2]=="h" and t["bound"]*1000>9*z.S
        print(t["seed"],t["j"],t["a"],t["b"],t["mask"],t["bound"]/z.S,t["empty_l"]/z.S)
    table("turnall_witness",ans,opts.write)
    table("turnall_margins",raw,opts.write)
    c.cfg.guard(opts,3600)
    print("Witnesses",sum("h"in d["mask"] for d in ans),len(ans),
          round(c.time.monotonic()-c.cfg.old.START,3))


if __name__=="__main__":
    if not __debug__:raise RuntimeError("Enable assertions")
    run(c.cfg.parse(__doc__))
