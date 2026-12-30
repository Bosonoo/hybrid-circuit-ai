"""Supplementary binary32 check after WEIGHWIRE. Not a replacement score."""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import argparse
import sys

import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import weighwire_eval as e
import weighwire_grade as g
import weighwire_recount as recount
from pairwire import table
from midwire_stress import channel


def copied(net,v,y,b,method):
    n=v.shape[2]
    if method=="group":
        widths=torch.full((12,36),float(n),dtype=v.dtype)
        if b:widths[5]=6
        z,_=channel(net,v[:,:,:6],widths)
        if n>6:z=torch.cat((z,z[...,5:6]),dim=2)
    elif method=="site":
        if not b:
            z,_,_=e.pair.flow(net,v,sorted_mean=False)
        else:
            p=v.new_zeros((36,n))
            h=v.new_zeros((36,1))
            state=[]
            for t in range(12):
                mean=p.mean(1,keepdim=True)
                if t==5:
                    mean=(p[:,:6]).mean(1,keepdim=True)
                p=net.p(p,mean.expand_as(p),h,v[t])
                h=h+.9*(mean-h)
                state.append(12*p)
            z=torch.stack(state)
    else:raise ValueError(method)
    assert z.isfinite().all()
    choice=e.pair.decisions(z,y)[0]
    if n==6 and method=="site"and not b:
        assert torch.equal(choice,e.pair.ordinary(net,v,y))
    top=z[3::4].double().topk(2,dim=2).values
    return choice,top[...,0]-top[...,1]


def get(q,order):
    rec=e.record({},0,0,q[:,order])
    return g.g.decode(rec)


def right(y):
    return {j for j,s in enumerate(y)if s==recount.Y[j]}


def trace(d,i,a,reverse,method,ordinary,tap,r):
    net=e.fit.read(d,i,a).float()
    order=torch.arange(36)
    if reverse:order=order.flip(0)
    batches=[e.pair.histories(6)[k]for k in order]
    scan={}
    before={}
    diffs=[]
    def collect(n,b,saved):
        v,y=e.pair.cues(n,batches)
        q,u=copied(net,v.float(),y,b,method)
        letters=get(q,order)
        if saved is not None:
            base=g.g.decode(saved)
            for j in range(36):
                for step in range(3):
                    x,t=base[j][step],letters[j][step]
                    if x==t:continue
                    margin=int(round(float(u[step,order[j]])*1.e15))
                    diffs.append(dict(seed=i,arm=a,method=method,n=n,tick=5 if b else -1,
                        j=j,decision=step,truth=recount.Y[j][step],
                        original=x,observed=t,gap=margin,was_right=int(base[j]==recount.Y[j]),
                        now_right=int(letters[j]==recount.Y[j])))
        return letters
    for n in (range(24,5,-1)if reverse else range(6,25)):
        scan[n]=collect(n,False,ordinary[n,0])
        before[n]=g.g.decode(ordinary[n,0])
    if method=="site":
        assert sum(x["n"]==6 for x in diffs)==int(r["delta32"])
    wide=g.g.first_bad(before,tuple(recount.Y)) or 24
    short=g.g.first_bad(scan,tuple(recount.Y)) or 24
    treatment={n:collect(n,True,tap.get((n,32)))for n in sorted({wide,short},reverse=reverse)}
    checks=[]
    for source,n in (("archived",wide),("selected",short)):
        y,z=map(right,(scan[n],treatment[n]))
        c=recount.difference(n,y,z)
        checks.append(dict(seed=i,arm=a,method=method,source=source,n=n,prior=wide,
                           bad6=36-len(right(scan[6])),won=len(z-y),lost=len(y-z),
                           **{k:str(v)for k,v in c.items()}))
    return checks,diffs


@torch.no_grad()
def run(args):
    d=e.fit.root(args.work)
    e.verify(d)
    base=g.load("ordinary",("n","mask"))
    tap=g.load("timing",("n","mask"))
    receipts=g.load("receipts")
    records=[]
    altered=[]
    for k in e.fit.PLANS[::(-1 if args.reverse else 1)]:
        e.guard(d)
        for m in ("site","group"):
            u,v=trace(d,*k,args.reverse,m,base[k],tap[k],receipts[k][()])
            records+=u
            altered+=v
    means=[]
    for a,m,s in product(("slots","tied"),("site","group"),("archived","selected")):
        r=[t for t in records if t["arm"]==a and t["method"]==m and t["source"]==s]
        assert len(r)==36
        z=[t for t in altered if t["arm"]==a and t["method"]==m]
        delta={k:str(sum(F(t[k])for t in r)/36)for k in ("types","label","moved","both")}
        means.append(dict(arm=a,method=m,source=s,first=sum(t["n"]!=t["prior"]for t in r),
                 sites=sum(t["tick"]<0 for t in z),switches=sum(t["tick"]>0 for t in z),
                 **delta))
    key=lambda row:tuple(row.values())
    for tag,rows in (("starts",records),("difference",altered),("means",means)):
        table("weigh_binary_"+tag,sorted(rows,key=key),args.write)
    e.guard(d)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("work",type=Path)
    p.add_argument("--reverse",action="store_true")
    p.add_argument("--write",action="store_true")
    if not __debug__:raise RuntimeError("Enable assertions")
    e.previous.setup()
    run(p.parse_args())
