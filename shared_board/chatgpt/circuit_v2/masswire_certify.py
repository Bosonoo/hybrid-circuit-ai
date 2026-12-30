"""MASSWIRE. Integer interval certificates plus a separate decimal implementation."""
import argparse
from decimal import Decimal as D, localcontext
import hashlib
import json
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
from pairwire_refit import ARMS, trained, setup, folder, START
from pairwire import table
from masswire_bound import S, Interval, decide, partition

LABEL = "abcdefx"


def exact_path(net, n):
    """Numerical audit with separate formulas, high precision and grouped means."""
    def cvt(field):
        return list(map(cvt,field)) if isinstance(field,list) else D.from_float(field)
    param = {k:cvt(v.tolist()) for k,v in net.state_dict().items()}
    rc = "p.learn.0.weight" in param
    prefix = "p.learn.0" if rc else "p.front.0"
    def affine(w,b,signals):
        return [sum((q*t for q,t in zip(z,signals,strict=True)),y)
                for z,y in zip(param[w],param[b],strict=True)]
    def layer(name,signal):
        return affine(name+".weight",name+".bias",signal)
    def logit(x):
        return D(1)/(D(1)+(-x).exp())
    def tanh(x):
        v=(x*2).exp()
        return (v-1)/(v+1)
    p=[D(0)]*4
    h=D(0)
    result=[]
    # n=None is the zero reciprocal limit.
    for event in (-1,0,1):
        for sample in range(4):
            light = sample != 3
            mean = p[-1] if n is None else (sum(p[:3])+(n-3)*p[-1])/n
            after=[]
            for j,old in enumerate(p):
                contact = (event==0 and j in (1,2)) or (event==1 and j in (0,1))
                bits = [event==-1 and j==0,contact,event==-1,event!=-1,False,False]
                if not light:
                    bits = [False]*5+[True]
                raw = [old,mean,h,*(int(b) for b in bits)]
                hidden = [tanh(t) for t in layer(prefix,raw)]
                if rc:
                    rate,drive,quiet = layer("p.learn.2",hidden)
                    z=old + logit(rate)*(logit(drive-2*logit(quiet)*h)-old)
                else:
                    prior = 2*old-1
                    g,k,b = affine("p.cell.weight_ih","p.cell.bias_ih",hidden)
                    u,v,w = affine("p.cell.weight_hh","p.cell.bias_hh",[prior])
                    r,m = logit(g+u),logit(k+v)
                    desired = tanh(b+r*w)
                    z=(1+desired+m*(prior-desired))/2
                after.append(z)
            h += D("0.9")*(mean-h)
            p=after
        result.append(p)
    return result


def certify(path,witness):
    for row,items in zip(path,witness,strict=True):
        for (a,b),x in zip(row,items,strict=True):
            assert D(a) <= x*S <= D(b)


def flags(y):
    return "".join(LABEL[v] if v!=-1 else "u" for v in y)


def bounds(net, i, arm, reverse):
    token = dict(seed=i,arm=arm)
    ex=Interval(net)
    items=[]
    count=0
    def store(low,high,v,gaps,point):
        items.append(dict(**token,low=low,high=high,answer=flags(v),kind=point,
                          open_gap=gaps[0],first_gap=gaps[1],last_gap=gaps[2]))
    numbers=[*range(6,65),96]
    for n in (numbers[::-1] if reverse else numbers):
        levels=ex.process(n,n)
        z=exact_path(net,n)
        certify(levels,z)
        count+=1
        store(n,n,*decide(levels),"point")
    print(i,arm,"points",len(numbers),round(time.monotonic()-START,2),flush=True)
    groups,visits = partition(ex,reverse)
    cur=65
    for j,(lo,hi,v,gaps) in enumerate(groups):
        assert lo==cur and (hi>=lo or (hi==0 and j==len(groups)-1))
        cur=hi+1
        if -1 not in v and (j in (0,len(groups)-1) or j%20==0):
            values=ex.process(lo,hi)
            for n in dict.fromkeys([lo,hi or None]):
                certify(values,exact_path(net,n))
                count+=1
        store(lo,hi,v,gaps,"range")
    assert cur==1
    items.sort(key=lambda r:(r["kind"],r["low"]))
    report=dict(**token,point_cells=len(numbers),range_checks=visits,leaves=len(groups),
                unresolved=sum("u" in x["answer"] for x in items),
                decimal=count,proof=hashlib.sha256(json.dumps(items,sort_keys=True).encode()).hexdigest())
    print(i,arm,"tail",report,round(time.monotonic()-START,2),flush=True)
    return items,report


def run(d,reverse):
    cells=[]
    records=[]
    with localcontext() as dc:
        dc.prec=78
        for i,arm in (ARMS[::-1] if reverse else ARMS):
            if time.monotonic()-START>=10800:
                raise RuntimeError("Three-hour limit")
            new,z=bounds(trained(d,i,arm),i,arm,reverse)
            cells.extend(new)
            records.append(z)
    cells.sort(key=lambda r:(r["seed"],r["arm"],r["kind"],r["low"]))
    records.sort(key=lambda r:(r["seed"],r["arm"]))
    return cells,records


if __name__=="__main__":
    cmd=argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("work",type=Path)
    cmd.add_argument("--write",action="store_true")
    cmd.add_argument("--reverse",action="store_true")
    args=cmd.parse_args()
    assert not (args.write and args.reverse)
    setup()
    local=folder(args.work)
    cells,records=run(local,args.reverse)
    for k in range(0,len(cells),5000):
        table(f"mass_bounds_{1+k//5000}",cells[k:k+5000],args.write)
    table("mass_proof",records,args.write)
    print("Verified seconds",round(time.monotonic()-START,3))
