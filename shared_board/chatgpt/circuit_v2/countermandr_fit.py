"""COUNTERMANDR. Matched message exposure for learning to reverse a decision."""
from collections import Counter
import time
import argparse
import sys
from pathlib import Path
import torch
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))
import letterboxr_cell as cell
import countermandr_cases as cases
import letterboxr_fit as base
from letterboxr_fit import init,check,read,keys,stamp,fingerprint,signature,sha,clean,store

LOCK="dc0f9600622629efd4523edf5725b7bf701e20cccb2d4ffbca0a3b3620bfb898"
CONDITIONS=base.CONDITIONS
FILES=base.FILES+("countermand_cases","countermandr_fit","countermandr_cases")


def folder(h,i,k,r):
    return h/("v2countermandr"+r+k+str(i))


def draws(i,n):
    rng=torch.Generator().manual_seed(cases.EPOCH+10003*i)
    full,left=divmod(cases.STEPS*cases.BATCH,n)
    assert (full,left)==(16,1888)
    seq=[torch.randperm(n,generator=rng) for _ in range(full)]
    seq.append(torch.randperm(3194,generator=rng)[:left])
    return torch.cat(seq).reshape(cases.STEPS,cases.BATCH)


def audit(h,i):
    port=keys(h)
    order=draws(i,4490).flatten().tolist()
    totals=Counter(order)
    results=[]
    for arm in cases.ARMS:
        messages=list(cases.lesson(arm))
        word=Counter()
        counts=Counter()
        lengths=[]
        for pos,(t,y) in enumerate(messages):
            x=port.encode(clean(t))
            lengths.append(len(x))
            for k in x:
                word[k]+=totals[pos]
            counts[y]+=totals[pos]
        assert min(lengths)>0 and sum(counts.values())==len(order)
        results.append(dict(inputs=sum(word.values()),pieces=signature(sorted(word.items())),
                   labels=signature(sorted(counts.items())),order=signature(order)))
    assert results[0]==results[1]
    for *_,pair in cases.exam():
        a,b=[port.encode(clean(t)) for t in pair]
        assert sorted(a)==sorted(b) and a!=b
    return results[0]


def settings(i,k,r):
    assert cases.seal()==LOCK
    examples=list(cases.lesson(r))
    seq=k in cell.STATES
    n=cases.STEPS if seq else 1
    m=len(examples)
    return dict(seed=i,arm=k,design=r,seal=LOCK,alphabet=base.ALPHABET,course=signature(examples),
        lessons=m,steps=n,optimizer="adam" if seq else "ridge",rate=cases.RATE if seq else 0.,
        l2=0. if seq else .5,clip=cases.CLIP if seq else 0.,parameters=cell.PARAMETERS[k],
        width=cell.STATES.get(k,0),projection=stamp(cell.matrix(i)) if seq else "none",
        exposure=n*cases.BATCH if seq else m,
        order=stamp(draws(i,m)) if seq else "once",gate=cell.THRESHOLD,
        software=str(torch.__version__),code={u:sha(Path(__file__).with_name(u+".py")) for u in FILES})


def load(h,i,k,r):
    p=folder(h,i,k,r)
    cfg=settings(i,k,r)
    d=check(p,cfg)
    w=torch.load(p/"values.pt",map_location="cpu",weights_only=True)
    assert fingerprint(w)==d["flat"]
    if k in cell.STATES:
        z=cell.Route(k,i)
        z.load_state_dict(w,strict=True)
        return z.requires_grad_(False).eval()
    return w["contact"]


def train(h,i,k,r):
    init(i)
    cfg=settings(i,k,r)
    p=folder(h,i,k,r)
    if (p/"trained.json").is_file():
        print(k,i,check(p,cfg)["flat"],"previously verified",flush=True)
        return
    p.mkdir(exist_ok=True)
    setup=p/"settings.json"
    if not setup.exists():
        store(setup,cfg)
    assert read(setup)==cfg
    port=keys(h)
    seq=[(port.encode(clean(t)),y) for t,y in cases.lesson(r)]
    messages,labels=map(list,zip(*seq))
    y=torch.tensor(labels)
    history=[]
    start=time.monotonic()
    if k in cell.STATES:
        net=cell.Route(k,i)
        before=fingerprint(net.state_dict())
        x=cell.inputs(messages)
        updates=draws(i,len(seq))
        optimizer=torch.optim.Adam(net.parameters(),lr=cases.RATE,foreach=False)
        for step,idx in enumerate(updates,1):
            z=x[idx]
            data=z[:,:int(z.ne(0).sum(1).max())]
            logits=net(data)
            loss=F.cross_entropy(logits,y[idx])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad=torch.nn.utils.clip_grad_norm_(net.parameters(),cases.CLIP,error_if_nonfinite=True)
            optimizer.step()
            if step==1 or step%64==0:
                history.append(dict(step=step,loss=float(loss.detach()),grad=float(grad),
                         hits=int((logits.argmax(1)==y[idx]).sum()),seconds=time.monotonic()-start))
                if step%384==0:
                    print(k,i,step,round(history[-1]["loss"],6),round(history[-1]["seconds"],2),flush=True)
        assert step==cfg["steps"]
        pars=net.state_dict()
        with torch.no_grad():
            logits=torch.cat([net(v) for v in x.split(128)])
    else:
        before="none"
        pars={"contact":cell.solve(messages,labels,k)}
        logits=cell.affine(messages,pars["contact"],k)
        history.append(dict(step=1,loss=float(F.cross_entropy(logits,y)),grad=0.,
                 hits=int((logits.argmax(1)==y).sum()),seconds=time.monotonic()-start))
    assert torch.isfinite(logits).all()
    _,pick=cell.decision(logits)
    flat=fingerprint(pars)
    path=p/"values.pt"
    if not path.exists():
        with path.open("xb") as f:
            torch.save(pars,f)
    assert fingerprint(torch.load(path,map_location="cpu",weights_only=True))==flat
    receipt=dict(settings=sha(setup),step=cfg["steps"],seen=cfg["exposure"],trace=history,
        weights=sha(path),flat=flat,past=before,parameters=sum(v.numel() for v in pars.values()),
        right=int((pick==y).sum()),status="complete",seconds=time.monotonic()-start,
        choices=stamp(pick),practice=stamp(logits))
    store(p/"trained.json",receipt)
    assert check(p,cfg)==receipt
    print(i,k,receipt["step"],receipt["right"],round(receipt["seconds"],2),flat,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("h",type=Path)
    cli.add_argument("i",type=int,choices=cases.SEEDS)
    cli.add_argument("r",choices=cases.ARMS)
    cli.add_argument("k",choices=(*CONDITIONS,"all"))
    args=cli.parse_args()
    init(args.i)
    print("verified",args.r,args.i,audit(args.h,args.i),flush=True)
    for mode in CONDITIONS if args.k=="all" else (args.k,):
        train(args.h,args.i,mode,args.r)
