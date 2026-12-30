"""TURNWIRE supplementary decisions. Compare every competing site at each step."""
from pathlib import Path
from itertools import groupby
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import turnwire as core
import turnwire_model as z
import turnwire_grade as g
from pairwire import table
from pinwire_finite import cues,trace,code,torch
from turnwire_refine import D


def scores(margins,segment):
    result=""
    for rivals in margins:
        gaps=[z.evaluate(h,segment) for h in rivals]
        low=min(l for l,h in gaps)
        high=min(h for l,h in gaps)
        assert low<=high
        result+=("1" if low*10**6>z.S else "0" if high*10**6<=z.S else "u")
    return result


def verify(learner,tag,r,j,models,back):
    plan=core.arguments(learner,r,j)
    net=core.slope.v.Interval(learner)
    view,truth=cues(r,[j],2*r+3)
    target=truth[:,0].tolist()
    proves=[]
    visits=0
    key=lambda t:(int(t["a"]),int(t["b"]))
    bins=[]
    for (a,b),records in groupby(models,key=key):
        axis=z.axis(a,b)
        jets=[]
        for i,row in enumerate(records):
            assert int(row["order"])==i and axis==(int(row["center"]),int(row["radius"]))
            jets.append((int(row["low"]),int(row["high"])))
        assert len(jets)==D+1
        bins.append((a,b,tuple(jets)))
    assert 1<=len(bins)<=64
    for a,b,record in sorted(bins,reverse=back):
        panels=[]
        axis=z.axis(a,b)
        assert z.formula(plan,net,r,D,axis,panels)==record
        margins=[[z.times(z.sub(row[k],v),12)
                  for c,v in enumerate(row) if c!=k]for row,k in zip(panels,target,strict=True)]
        visits+=1
        stack=[(a,b)]
        while stack:
            l,h=stack.pop()
            if visits<8000:
                visits+=1
                ans=scores(margins,z.segment(l,h,axis) if axis[1] else z.O)
            else:
                ans="u"*len(target)
            if l<h and "u" in ans and visits<8000:
                mid=(l+h)//2
                stack.extend([(mid+1,h),(l,mid)])
                continue
            proves.append(dict(**tag,r=r,j=j,a=l,b=h,word=ans))
    ordered=sorted(proves,key=lambda q:q["a"])
    at=1536
    for t in ordered:
        assert at==t["a"]<=t["b"]
        at=t["b"]+1
    assert at==max(t[1] for t in bins)+1
    # Independent check of every boundary that changes the success pattern.
    checks={1536,at-1}
    for p,q in zip(ordered,ordered[1:]):
        if p["word"]!=q["word"]:
            checks.update((p["b"],q["a"]))
    control=[]
    for n in sorted(checks,reverse=back):
        word=next(p["word"] for p in ordered if p["a"]<=n<=p["b"])
        _,w=trace(learner,view,n,r,truth)
        sample=w[:,0].tolist()
        bits="".join(str(int(l==k)) for l,k in zip(sample,target,strict=True))
        assert all(a=="u" or a==b for a,b in zip(word,bits,strict=True))
        control.append(dict(**tag,r=r,j=j,n=n,actual=code(sample),goal=code(target),word=bits))
    return ordered,control,visits


def run(opt):
    assert opt.group=="rep"
    selected=g.inputs()
    models=g.read("turnjet_models")
    leaves=[]
    control=[]
    work=[]
    for tag,learner in core.cfg.models(opt):
        who=tag["seed"],tag["arm"]
        if who not in selected:continue
        r,e,side=selected[who]
        learner.double()
        for j in sorted(range(2**r),reverse=opt.reverse):
            core.cfg.guard(opt,3600)
            rows=[t for t in models if (int(t["seed"]),t["arm"])==who and int(t["j"])==j]
            with torch.no_grad():
                q,k,cost=verify(learner,tag,r,j,rows,opt.reverse)
            leaves.extend(q)
            control.extend(k)
            work.append(dict(**tag,r=r,j=j,visits=cost,unknown=sum("u" in t["word"] for t in q)))
            assert cost<=8000 and q[-1]["b"]+1==1<<e
            print(tag,j,cost,len(q),work[-1]["unknown"],flush=True)
    for name,rows in [("panels",leaves),("references",control),("steps",work)]:
        rows.sort(key=lambda v:(v["seed"],v["arm"],v["j"],v.get("a",v.get("n"))))
        table("turnall_"+name,rows,opt.write)
    core.cfg.guard(opt,3600)
    print("Full-history comparisons",round(core.time.monotonic()-core.cfg.old.START,3))


if __name__=="__main__":
    if not __debug__:raise RuntimeError("Enable assertions")
    run(core.cfg.parse(__doc__))
