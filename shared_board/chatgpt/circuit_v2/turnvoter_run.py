"""TURNVOTER. Change only the never-practised embedding rows at a frozen gate."""
from pathlib import Path
import argparse
import sys
import time
from hashlib import sha256
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import turnvote_run as old
from turnvote_run import cell,p,cases,read,store,signature,digest

ARMS=("identity","neutral","mean","rotated","skip")
CODE=(*old.CODE,"turnvoter_run")


def folder(h,k,i):
    return h/("v2turnvoter"+k+str(i))


def learned(ids):
    return {x for s,_ in cases.course() for x in ids[s]}


def live(seq,mode,seen):
    if mode=="skip":
        return [x for x in seq if x in seen]
    return seq


def adjust(embedding,mode,seen):
    assert mode in ARMS and min(seen)>=8
    frozen=torch.tensor(sorted(seen))
    free=torch.tensor(sorted(set(range(8,len(embedding)))-seen))
    tab=embedding.clone()
    if mode=="rotated":
        tab[free]=embedding[free.roll(1)]
    if mode=="mean":
        tab[free]=embedding[frozen].mean(0)
    if mode=="neutral":
        tab[free]=0.
    assert torch.equal(tab[frozen],embedding[frozen])
    assert torch.equal(tab[:8],embedding[:8])
    return tab


def coeff(model):
    return signature({n:sha256(v.detach().numpy().tobytes()).hexdigest() for n,v in model.state_dict().items()})


def duplicates(ids,seen,k,arm):
    def code(t):
        x=ids[t]
        if arm in ("neutral","mean"):
            x=[z if z in seen else -2 for z in x]
        else:
            x=live(x,arm,seen)
        # A common row preserves the raw token's place under the sorted comparator.
        if k=="sorted":
            x=sorted(live(ids[t],arm,seen))
            if arm in ("neutral","mean"):
                x=[z if z in seen else -2 for z in x]
        return x
    return sum(code(x+e)==code(y+e) for e in cases.SUFFIX for x,y in cases.blind())


def setup(h,k,i,ids):
    q=old.folder(h,k,i)
    assert old.setup(k,i,ids)==read(q/"settings.json")
    assert read(q/"restart.json")==old.receipt(q,read(q/"result.json"))
    seen=learned(ids)
    counts=[sum(x not in seen for x in ids[s]) for s in cases.hold()]
    return dict(mode=k,seed=i,practice=len(seen),added=len({x for s in cases.hold() for x in ids[s]}-seen),
          absence=signature(counts),unaffected=counts.count(0),minimum=min(len(live(ids[s],"skip",seen)) for s in cases.hold()),
          arms=list(ARMS),source=digest(q/"restart.json"),fit=digest(q/"fit.json"),lock=p.LOCK,
          code={s:digest(Path(__file__).with_name(s+".py")) for s in CODE})


def compare(d,baseline,ids,mode,k):
    total,here=p.analyse(ids,d)
    _,before=p.analyse(ids,baseline)
    changes=[]
    counts=dict(plus=0,minus=0,flipped=0)
    for a,b in zip(here,before,strict=True):
        assert all(a[x]==b[x] for x in ("j","tail","group","twin","equal"))
        if a["group"]=="blind":
            flag=int(a["yes"]!=b["yes"])+int(a["no"]!=b["no"])
            plus=int(a["pair"]>b["pair"])
            minus=int(a["pair"]<b["pair"])
            changes.append(dict(j=a["j"],tail=a["tail"],equal=a["equal"],pair=a["pair"],
                 yes=a["yes"],no=a["no"],pro=a["pro"],con=a["con"],plus=plus,minus=minus,flipped=flag))
            counts["flipped"]+=flag
            counts["plus"]+=plus
            counts["minus"]+=minus
    assert len(changes)==384
    counts["collision"]=duplicates(ids,learned(ids),k,mode)
    return dict(**total,**counts),changes


def summarize(root,ids,k,i,out):
    previous=read(old.folder(root,k,i)/"result.json")["drives"]
    assert out["identity"]["drives"]==previous
    known=learned(ids)
    keep=np.array([set(ids[s])<=known for s in cases.hold()])
    rows={}
    for arm in ARMS:
        x=out[arm]
        assert np.array_equal(np.array(x["drives"])[keep],np.array(previous)[keep])
        stats,delta=compare(x["drives"],previous,ids,arm,k)
        assert 0<=x["maximum"]<1.e-4
        rows[arm]=dict(**stats,delta=signature(delta))
    return rows


@torch.no_grad()
def trial(h,k,i,ids,cfg):
    src=old.folder(h,k,i)
    model=old.restored(src)
    torch.manual_seed(188093+i)
    base=cell.Vote(k)
    fit=read(src/"fit.json")
    assert coeff(model)==fit["parameters"]
    seen=learned(ids)
    original=model.sense.weight.clone()
    missing=sorted(set(range(8,cell.INPUT))-seen)
    assert torch.equal(original[missing],base.sense.weight[missing])
    assert not torch.equal(original[sorted(seen)],base.sense.weight[sorted(seen)])
    packets={}
    for mode in ARMS:
        model.sense.weight.copy_(adjust(original,mode,seen))
        tokens={s:live(ids[s],mode,seen) for s in cases.hold()}
        scores,delta=old.evaluate(model,tokens,k)
        packets[mode]=dict(drives=scores,weights=coeff(model),maximum=delta)
        print(k,i,mode,round(delta,7),flush=True)
    assert coeff(model)==fit["parameters"]
    totals=summarize(h,ids,k,i,packets)
    return dict(settings=signature(cfg),outputs=packets,totals=totals,
           initial=coeff(base),fitted=coeff(model),unchanged=len(missing))


def main(h,k,i,restart):
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    t=time.monotonic()
    ids=p.tape()
    q=folder(h,k,i)
    q.mkdir(exist_ok=True)
    cfg=setup(h,k,i,ids)
    if restart:
        assert cfg==read(q/"settings.json")
    store(q/"settings.json",cfg)
    data=trial(h,k,i,ids,cfg)
    if restart:
        assert data==read(q/"result.json")
    h0=store(q/"result.json",data)
    if restart:
        store(q/"restart.json",dict(result=h0,settings=digest(q/"settings.json"),counts=signature(data["totals"])))
    elapsed=time.monotonic()-t
    clock=q/("repeat.json" if restart else "time.json")
    if not clock.exists():
        store(clock,dict(seconds=elapsed,result=h0))
    print(k,i,restart,[v["blind"] for v in data["totals"].values()],round(elapsed,1),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("h",type=Path)
    cli.add_argument("k",choices=cell.MODES)
    cli.add_argument("i",type=int,choices=(1,2,3))
    cli.add_argument("--restart",action="store_true")
    main(**vars(cli.parse_args()))
