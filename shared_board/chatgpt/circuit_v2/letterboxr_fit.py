"""Fit a static destination contact. No action examples, held messages or answers enter the loss."""
import time
import math
import json
import argparse
import sys
from hashlib import sha256
from pathlib import Path
import torch
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))
import letterboxr_cell as cell
import letterboxr_cases as cases
from letterbox_scores import clean,SheetAlphabet,sha,signature
from book_train import store
from scriptorium_data import ALPHABET

LOCK="ca0122b743095b83a11ccf1237a5a0ddf3807842c91155819e6be3df2dd0c60d"
FILES=("letterboxr_cell","letterboxr_cases","letterboxr_fit","letterbox_scores","inkwell_cases",
       "inkwell_cell","autograph_cases","autograph_course","ribbon_port","galley_cell")
CONDITIONS=("bag","local","rc","gru")


def read(p):
    return json.loads(p.read_bytes())


def init(i):
    torch.manual_seed(cases.EPOCH+i)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def keys(h):
    p=h/"v2books"/"edition1"/"alphabet.json"
    assert sha(p)==ALPHABET
    return SheetAlphabet(p)


def folder(h,i,k):
    return h/("v2letterboxr"+k+str(i))


def draws(i,n):
    rng=torch.Generator().manual_seed(cases.EPOCH+10003*i)
    need=cases.STEPS*cases.BATCH
    seq=torch.cat([torch.randperm(n,generator=rng) for _ in range(math.ceil(need/n))])
    return seq[:need].reshape(cases.STEPS,cases.BATCH)


def stamp(tensor):
    return sha256(tensor.detach().contiguous().numpy().tobytes()).hexdigest()


def fingerprint(d):
    return signature([(k,stamp(d[k])) for k in sorted(d)])


def settings(i,k):
    assert cases.freeze()==LOCK
    examples=list(cases.lesson())
    seq=k in cell.STATES
    n=cases.STEPS if seq else 1
    m=len(examples)
    return dict(seed=i,arm=k,seal=LOCK,alphabet=ALPHABET,course=signature(examples),
        lessons=m,steps=n,optimizer="adam" if seq else "ridge",rate=cases.RATE if seq else 0.,
        l2=0. if seq else .5,clip=cases.CLIP if seq else 0.,parameters=cell.PARAMETERS[k],
        width=cell.STATES.get(k,0),projection=stamp(cell.matrix(i)) if seq else "none",
        exposure=n*cases.BATCH if seq else m,
        order=stamp(draws(i,m)) if seq else "once",gate=cell.THRESHOLD,
        software=str(torch.__version__),code={u:sha(Path(__file__).with_name(u+".py")) for u in FILES})


def check(p,cfg,take=read):
    assert take(p/"settings.json")==cfg
    d=take(p/"trained.json")
    assert d["settings"]==sha(p/"settings.json") and d["weights"]==sha(p/"values.pt")
    assert d["step"]==cfg["steps"] and d["seen"]==cfg["exposure"]
    steps=d["trace"]
    assert steps[-1]["step"]==d["step"] and all(all(math.isfinite(x) for x in row.values()) for row in steps)
    assert d["parameters"]==cfg["parameters"] and 0<=d["right"]<=cfg["lessons"]
    assert d["past"]!=d["flat"]
    return d


def load(h,i,k):
    p=folder(h,i,k)
    cfg=settings(i,k)
    d=check(p,cfg)
    w=torch.load(p/"values.pt",map_location="cpu",weights_only=True)
    assert fingerprint(w)==d["flat"]
    if k in cell.STATES:
        z=cell.Route(k,i)
        z.load_state_dict(w,strict=True)
        return z.requires_grad_(False).eval()
    return w["contact"]


def train(h,i,k):
    init(i)
    cfg=settings(i,k)
    p=folder(h,i,k)
    if (p/"trained.json").is_file():
        print(k,i,check(p,cfg)["flat"],"previously verified",flush=True)
        return
    p.mkdir(exist_ok=True)
    setup=p/"settings.json"
    if not setup.exists():
        store(setup,cfg)
    assert read(setup)==cfg
    port=keys(h)
    seq=[(port.encode(clean(t)),y) for t,y in cases.lesson()]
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
    cli.add_argument("k",choices=(*CONDITIONS,"all"))
    args=cli.parse_args()
    for mode in CONDITIONS if args.k=="all" else (args.k,):
        train(args.h,args.i,mode)
