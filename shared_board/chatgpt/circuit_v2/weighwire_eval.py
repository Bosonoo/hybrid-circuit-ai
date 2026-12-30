"""WEIGHWIRE. Score the second set of paired replications after both refits."""
from pathlib import Path
import argparse
import json
import sys
import time
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import weighwire_fit as fit
import midwire_stress as base
from midwire_stress import record,project,pair,previous,guard
from pairwire import table


def verify(d):
    fits={}
    starts=set()
    for i,a in fit.PLANS:
        guard(d)
        r=fit.receipt(d,i,a)
        assert r==json.loads(fit.target(d,i,a,"again.json").read_bytes())
        obj=fit.read(d,i,a)
        v=r["fit"]
        assert v["initial"] not in starts
        starts.add(v["initial"])
        assert v["total"]==obj.n
        fits[i,a]=v
    assert len(starts)==72==len(fits)
    assert len(set(v["course"] for v in fits.values()))==36
    for (i,a),v in fits.items():assert fits[i,"tied"]["course"]==v["course"]
    return list(fits.values())


def profile(j,n):
    """Tick five. The pair of multipliers concerns opener, other deviations."""
    x=1/n
    if j==9:return 1/6,x
    if j==10:return x,1/6
    assert 0<=j<=8
    return (x*(8-j)/8+j/48,)*2


def fraction(net,tag,n,scan,perturbed,reverse):
    # Evaluate j=0,..,8, split contrasts j=9 and 10. Use one profile
    # over a full 36-case set. The scorer is never told the correct choices.
    roster=pair.histories(6)
    order=torch.arange(36)
    if reverse:order=order.flip(0)
    v,y=pair.cues(6,[roster[k]for k in order])
    assert v.dtype==torch.float64 and y[0].eq(0).all()
    out=[]
    target=next(r for r in perturbed if r["mask"]==32)
    for j in sorted(range(11),reverse=reverse):
        x,z=profile(j,n)
        h=v.new_zeros((36,1))
        p=v.new_zeros((36,6))
        records=[]
        for t in range(12):
            other=p[:,5:]
            signal=p[:,:5]-other
            if t==5:
                m=other+x*signal[:,:1]+z*signal[:,1:].sum(1,keepdim=True)
            else:
                m=other+signal.sum(1,keepdim=True)/n
            p=net.p(p,m.expand_as(p),h,v[t])
            h=h+.9*(m-h)
            records.append(12*p)
        vals=torch.stack(records)
        assert vals.isfinite().all()
        choice,margin=project(vals,y,n)
        choice=choice[:,order]
        assert torch.equal(choice[0],scan[n][0])
        if j==0:assert torch.equal(choice,scan[n])
        c=record(tag,n,j,choice)
        if j==8:assert all(c[k]==target[k]for k in ("open","first","second"))
        # Distance to the decision boundary, floored in 10^-9 score units.
        zgap=torch.min(torch.abs(margin-1.e-6)).item()
        distance=int(zgap*1.e9)
        c["distance"]=distance
        out.append(c)
    return out


def emit(key,rows,write):
    def order(q):
        return tuple(q.get(k,0)for k in ("seed","arm","n","j","mask"))
    data=sorted(rows,key=order)
    for j in range(0,len(data),4000):
        table("weigh_"+key+"_"+str(1+j//4000),data[j:j+4000],write)


@torch.no_grad()
def run(d,reverse,write):
    fits=verify(d)
    scores=[]
    panels=[]
    natural=[]
    masks=[]
    edits=[]
    for i,a in fit.PLANS[::(-1 if reverse else 1)]:
        guard(d)
        net=fit.read(d,i,a)
        tag=dict(seed=i,arm=a)
        p,l=base.panel(net,tag,reverse)
        panels+=l
        scan,t,n0,diff=base.full(net,tag,reverse)
        natural+=t
        scores.append(dict(**p,nstar=n0,delta32=diff))
        for n in sorted({12,14,n0 or 24},reverse=reverse):
            control=base.intervention(net,tag,n,scan,reverse)
            masks+=control
            edits+=fraction(net,tag,n,scan,control,reverse)
        print(i,a,"recorded",round(time.monotonic()-base.START,3),flush=True)
    for key,data in (("fits",fits),("receipts",scores),("ordinary",natural),
                     ("panel",panels),("timing",masks),("profiles",edits)):
        emit(key,data,write)
    guard(d)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work",type=Path)
    parser.add_argument("--reverse",action="store_true")
    parser.add_argument("--write",action="store_true")
    opts=parser.parse_args()
    previous.setup()
    run(fit.root(opts.work),opts.reverse,opts.write)
