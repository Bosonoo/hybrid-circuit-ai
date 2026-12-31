"""Exact output-score checks for the secondary FOURCORNERS analysis.

Stored scores are integer multiples of 2^-149. All underlying scores are
finite real float32. No trained states in the output. PyTorch is needed
only for the initial export and independent regeneration of the scores.
"""
from pathlib import Path
from fractions import Fraction
from collections import defaultdict
from itertools import product
import argparse
import math
import shutil
import sys
import time

import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fourcorners_cases as c
import fourcorners_scores as scores
from exception_sources import Audit
import factortable_layout as io
import transversal_cover as cv

UNIT = 2**149
T = Fraction.from_float(io.GAP) * UNIT
assert T.denominator == 1
GAP = int(T)
PREFIX = scores.PREFIX + "gap_"


def units(value):
    x, y = value.as_integer_ratio()
    assert UNIT % y == 0
    return x*(UNIT//y)


def radius(x):
    """Numerator, in units of 2^-150, for an arbitrary real perturbation."""
    return max(0, x-GAP)


def records():
    return [(t,s,d) for t,s in product(c.TABLES,c.STARTS) for d in ("left","right")]


def flag(t):
    return 1 if t == "left" else -1


def entry(y, cell, chosen, peer, block, loc):
    """Retain both opposed scores and the strongest other alternative."""
    assert len(y)==23 and all(math.isfinite(x) for x in y) and chosen!=peer
    top = sorted(range(23), key=lambda i:(-y[i], i))
    pick = top[0] if y[top[0]]-y[top[1]]>io.GAP else 23
    e = next(x for x in top if x!=chosen)
    row = dict(cell=cell, block=block, loc=loc, taught=chosen, other=peer, rival=e,
               winner=pick, score=units(y[chosen]), counter=units(y[peer]), best=units(y[e]))
    assert (pick==chosen)==(row["score"]-row["best"]>GAP)
    return row


def collect(root, backward, tick):
    import torch
    import factortable_exam as parent
    import grover_run as base
    import fourcorners_train as train
    import fourcorners_exam as exam
    tr=train.engine()
    tr.setup()
    root=tr.access(root/c.PREFIX)
    exam.verify(tr,root)
    chosen=c.principal_masks()["physical"]
    mask=torch.tensor([a=="a" for a in chosen],dtype=torch.bool)
    events={}
    review={}
    old, predictions=scores.raw()
    with torch.no_grad():
        for job in sorted(records(),reverse=backward):
            tick()
            t,s,d=job
            spec,model,opt,_,_=tr.make(job)
            receipt=tr.restore(root/c.name(*job),8000,spec,model,opt)
            assert base.digest(model.state_dict())==receipt["model"]
            model.eval()
            data,_=tr.data(t,d,final=True)
            h=model(data[1][:,:2])[1]
            hidden=torch.cat((*h[0],*h[1]),dim=1)
            pairs=torch.cartesian_prod(torch.arange(115),torch.arange(115))
            # Reverse both batch order and order within each batch, retaining
            # batch shapes exactly. Restore original order before comparison.
            batches=list(pairs.split(512))
            answers=[]
            for chunk in (batches[::-1] if backward else batches):
                a,b=(chunk.flip(0) if backward else chunk).T
                pieces=torch.where(mask,hidden[a],hidden[b]).split(32,dim=1)
                x,y,z,w=pieces
                out,_=model(torch.full((len(chunk),1),47,dtype=torch.long),((x,y),(z,w)))
                answers.append(out)
            logits=torch.cat(answers)
            if backward:
                logits=logits.flip(0)
            assert logits.dtype==torch.float32 and logits.shape==(115**2,23)
            assert parent.classify(logits).tolist()==predictions[job+("physical",)]
            ordinary=model(data[0])[0]
            assert ordinary.dtype==torch.float32
            assert parent.classify(ordinary).tolist()==old[job][:300]
            goals=[[x[2] for x in c.decks(t,a)[0]] for a in ("left","right")]
            l,r=(torch.tensor(x) for x in goals)
            def avg(tab):
                return torch.nn.functional.cross_entropy(ordinary.double(),tab).item()
            loss_left,loss_right=avg(l),avg(r)
            numbers=ordinary.tolist()
            diff=sum(units(a[i])-units(a[j]) for a,i,j in zip(numbers,*goals,strict=True))
            assert abs((loss_right-loss_left)-diff/(300*UNIT))<1e-11
            review[job]=dict(table=t,seed=s,arm=d,model=receipt["model"],
                             intact=base.digest(ordinary), scores=base.digest(logits),
                             loss_L=format(loss_left,".12f"),loss_R=format(loss_right,".12f"),
                             change=diff)
            full=c.full(t)
            edges=[x[:2] for x in full[300:415]]
            g=Audit(23,edges,backward)
            pairs0=logits.tolist()
            for j,ids in enumerate(c.assignment(t)[3]):
                for loc,i in enumerate(ids):
                    a,b=[z[i] for z in goals]
                    if d=="right":
                        a,b=b,a
                    for p in [-1]+[u for u,_,ok in g.support(full[i][:2]) if ok]:
                        row=entry(numbers[i] if p<0 else pairs0[p],i,a,b,j,loc)
                        events[job+(i,p)]=dict(table=t,seed=s,arm=d,pair=p,**row)
    return [events[k] for k in sorted(events)], [review[k] for k in sorted(review)]


def compare_forced(g, groups, gaps):
    """Binary search the three threshold crossings without listing matchings."""
    values=sorted(set(gaps.values()))
    memo={}
    def study(rank):
        if rank not in memo:
            hit={p:val>=values[rank] for p,val in gaps.items()}
            memo[rank]=scores.extrema(g,groups,hit)
        return memo[rank]
    def boundary(key):
        left,right=0,len(values)
        assert study(left)[key]>0
        while left+1<right:
            j=(left+right)//2
            if study(j)[key]:
                left=j
            else:
                right=j
        return values[left]
    return tuple(boundary(k) for k in ("F4","W4","B4"))


def compare_all(n,edges,groups,gaps,backward,tick,cap=2**17):
    """Ranks preserve exact order. No conversion of scores to approximate floats."""
    values=sorted(set(gaps.values()))
    rank={x:j for j,x in enumerate(values)}
    width=len(edges)
    assert 0<len(values)<2**15
    grid=np.full((width,width),-1,dtype=np.int16)
    for p,v in gaps.items():
        grid[divmod(p,width)]=rank[v]
    block_min=[len(values)]*len(groups)
    block_max=[-1]*len(groups)
    lower,upper=len(values),-1
    total=0
    for m,used in cv.blocks(n,edges,reverse=backward,cap=cap):
        total+=m
        tick()
        x=np.full((n,m),-1,np.int16)
        y=np.full((n,m),-1,np.int16)
        for pos,bitmap in enumerate(used):
            if not bitmap:
                continue
            k=np.unpackbits(np.frombuffer(bitmap.to_bytes((m+7)//8,"little"),np.uint8),
                            bitorder="little",count=m).view(np.bool_)
            i,j=edges[pos]
            assert np.all(x[i,k]<0) and np.all(y[j,k]<0)
            x[i,k]=pos
            y[j,k]=pos
        assert min(x.min(),y.min())>=0
        best=np.full(m,-1,np.int16)
        for j,block in enumerate(groups):
            least=np.minimum.reduce([grid[x[i],y[k]] for i,k in block])
            assert least.min()>=0
            block_min[j]=min(block_min[j],int(least.min()))
            block_max[j]=max(block_max[j],int(least.max()))
            best=np.maximum(best,least)
        lower=min(lower,int(best.min()))
        upper=max(upper,int(best.max()))
    assert total>0 and max(block_min)<=lower<=upper==max(block_max)
    return tuple(values[i] for i in (max(block_min),lower,upper)),total

def derive(backward,tick):
    natural,original=scores.raw()
    samples=defaultdict(dict)
    def key(r):
        return int(r["table"]),int(r["seed"]),r["arm"]
    for row in io.load(PREFIX+"entries"):
        addr=int(row["cell"]),int(row["pair"])
        z=samples[key(row)]
        assert addr not in z
        z[addr]={k:int(v) for k,v in row.items() if k not in ("arm","table","seed")}
    ref={key(v):v for v in io.load(PREFIX+"loss")}
    assert set(samples)==set(records())==set(ref)
    checks={}
    for r in io.load(scores.PREFIX+"quads"):
        if (r["decay"],r["split"],r["mode"])==("1","physical","paired"):
            checks[int(r["table"]),int(r["seed"])]=r
    counts=defaultdict(int)
    for r in io.load(scores.PREFIX+"patterns"):
        if (r["decay"],r["split"],r["mode"])==("1","physical","paired"):
            counts[int(r["table"]),int(r["seed"])]+=int(r["matches"])
    stats={}
    contrasts={}
    for t,s in sorted(checks,reverse=backward):
        tick()
        f=c.full(t)
        g=Audit(23,[x[:2] for x in f[300:415]],backward)
        ids=c.assignment(t)[3]
        groups=[[f[i][:2] for i in rows] for rows in ids]
        support=[scores.select_sources(g,[f[i] for i in w]) for w in ids]
        united={}
        for d in ("left","right"):
            job=t,s,d
            intact=samples[job]
            present=set()
            ksum=0
            for j,quartet in enumerate(ids):
                adj=0
                for q,i in enumerate(quartet):
                    a,b=c.BLOCKS[t][j][-2:]
                    if (q in (1,2))!=(d=="right"):
                        a,b=b,a
                    for p in [-1]+[u for u,_ in support[j][q]]:
                        data=intact[i,p]
                        present.add((i,p))
                        winner=(natural[job][i] if p<0 else original[job+("physical",)][p])
                        assert data["winner"]==winner
                        assert (data["taught"],data["other"])==(a,b)
                        assert (data["loc"],data["block"])==(q,j)
                        assert data["best"]>=data["counter"] and data["rival"]!=a
                        if data["rival"]==b:
                            assert data["best"]==data["counter"]
                        lead=data["score"]-data["best"]
                        assert (winner==a)==(lead>GAP)
                        if p==-1:
                            adj+=flag(d)*(data["score"]-data["counter"])
                        elif d=="left":
                            assert p not in united
                            united[p]=lead
                        else:
                            united[p]=min(united[p],lead)
                ksum+=adj
                contrasts[job+(j,)]=dict(table=t,seed=s,arm=d,block=j,contrast=adj)
            assert present==set(intact)
            assert ksum==int(ref[job]["change"])
            assert abs(float(ref[job]["loss_R"])-float(ref[job]["loss_L"])-ksum/(300*UNIT))<1.e-10
        vals=compare_forced(g,support,united)
        vals2,n=compare_all(23,g.edges,groups,united,backward,tick,2**16 if backward else 2**17)
        assert vals==vals2 and n==counts[t,s]
        for x,k in zip(vals,("F4","W4","B4"),strict=True):
            assert (x>GAP)==(int(checks[t,s][k])>0)
        stats[t,s]=dict(table=t,seed=s,total=n,**dict(zip("ABC",vals,strict=True)),
                        **{"R"+k:radius(x) for k,x in zip("ABC",vals,strict=True)})
    assert len(stats)==9 and len(contrasts)==108
    return [stats[k] for k in sorted(stats)], [contrasts[k] for k in sorted(contrasts)]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("work",nargs="?",type=Path)
    p.add_argument("--write",action="store_true")
    p.add_argument("--reverse",action="store_true")
    p.add_argument("--elapsed",type=float,default=0.)
    args=p.parse_args()
    start=time.monotonic()
    if not __debug__ or (args.write and (args.reverse or args.work is None)):
        p.error("invalid options")
    def tick():
        dt=time.monotonic()-start
        assert 0<=args.elapsed and dt+args.elapsed<3600
        if args.write:
            assert shutil.disk_usage(HERE).free > 17*2**30
        return round(dt,3)
    tick()
    if args.work is not None:
        group,identity=collect(args.work,args.reverse,tick)
        io.save(PREFIX+"entries",group,args.write,per=2000)
        io.save(PREFIX+"loss",identity,args.write)
    rows,detail=derive(args.reverse,tick)
    io.save(PREFIX+"radii",rows,args.write)
    io.save(PREFIX+"contrast",detail,args.write)
    for row in rows:
        print(row["table"],row["seed"],*(round(row["R"+k]/(2*UNIT),6) for k in "ABC"))
    print("Elapsed",tick())


if __name__=="__main__":
    main()
