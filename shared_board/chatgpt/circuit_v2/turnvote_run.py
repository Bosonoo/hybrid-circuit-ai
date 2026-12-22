"""TURNVOTE. Practice-only targets for permission to discount an old document."""
from pathlib import Path
import sys
import argparse
import time
import random
from hashlib import sha256
import json
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import turnvote_panel as p
import turnvote_cell as cell
from turnvote_panel import cases,signature
from flyleafr_cell import fit,Charge

UPDATES=900
BATCH=48
LR=.003
MODES=("original","extended",*cell.MODES)
CODE=("turnvote_cell","turnvote_cases","turnvote_panel","turnvote_run","lastclause_cases",
      "flyleafr_cell","flyleafr_cases")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(q):
    return json.loads(q.read_bytes())


def store(q,z):
    if not q.exists():
        with q.open("x",encoding="utf8",newline="\n") as stream:
            json.dump(z,stream,separators=(",",":"),ensure_ascii=True,sort_keys=True,allow_nan=False)
            stream.write("\n")
    assert read(q)==z
    return digest(q)


def folder(h,k,i):
    return h/("v2turnvote"+k+str(i))


def batches(i,n):
    rng=random.Random(6800227+4027*i)
    return [rng.sample(range(n),BATCH) for _ in range(UPDATES)]


def setup(k,i,ids):
    plastic=k in cell.MODES
    assert (plastic and i in (1,2,3)) or (not plastic and i==0)
    n=480 if k=="original" else len(cases.course())
    lessons=cases.course()[:n]
    plan=batches(i,n) if plastic else []
    return dict(mode=k,seed=i,schedule=signature(plan),archive=p.LOCK,lines=n,
           train=signature(lessons),tokens=sum(len(ids[x]) for x,_ in lessons),
           overlap=p.overlap(ids),rate=LR if plastic else 0.,updates=len(plan),batch=BATCH if plastic else 0,
           clip=1.,alphabet=p.alphabet(),codes=signature(ids),
           scripts={q:digest(Path(__file__).with_name(q+".py")) for q in CODE},
           library=str(torch.__version__),numpy=str(np.__version__))


def pad(rows):
    m=max(map(len,rows))
    return torch.tensor([r+[0]*(m-len(r)) for r in rows],dtype=torch.long)


def train(model,ids,i,plan):
    examples=cases.course()
    x=pad([ids[q] for q,_ in examples])
    y=torch.tensor([int(a>0) for _,a in examples],dtype=torch.float32)
    opt=torch.optim.Adam(model.parameters(),lr=LR)
    history=[]
    for n,rows in enumerate(plan,1):
        t=x[rows]
        scores=model(t[:,:t.ne(0).sum(1).max()])
        loss=torch.nn.functional.binary_cross_entropy_with_logits(scores,y[rows])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        correct=int(((scores>0)==y[rows].bool()).sum())
        history.append([n,float(loss.item()),float(norm),correct])
        if n in (1,225,450,675,900):
            print(model.mode,i,n,round(loss.item(),6),correct,flush=True)
    return history


@torch.no_grad()
def evaluate(model,ids,k):
    model.eval()
    x=pad([ids[s] for s in cases.hold()])
    # Match the exact on-device threshold in single-line operation.
    out=torch.cat([model(w) for w in x.split(96)]).tanh()
    single=torch.tensor([model.drive(ids[s]) for s in cases.hold()])
    delta=float((out-single).abs().max())
    assert torch.equal(single>0,out>0) and delta<1.e-4
    return single.tolist(),delta


def restored(q):
    settings=read(q/"settings.json")
    netpath=q/"contact.pt"
    proof=read(q/"fit.json")
    assert digest(netpath)==proof["checkpoint"] and proof["settings"]==digest(q/"settings.json")
    network=cell.Vote(settings["mode"])
    network.load_state_dict(torch.load(netpath,map_location="cpu",weights_only=True))
    assert cell.count(network)==proof["coefficients"]
    return network.eval().requires_grad_(False)


def rebuild(q,ids,cfg):
    k,i=cfg["mode"],cfg["seed"]
    history=[]
    if k in cell.MODES:
        plan=batches(i,cfg["lines"])
        assert signature(plan)==cfg["schedule"]
        torch.manual_seed(188093+i)
        model=cell.Vote(k)
        params=cell.count(model)
        history=train(model,ids,i,plan)
        file=q/"contact.pt"
        with file.open("xb") as stream:
            torch.save(model.state_dict(),stream)
        proof=digest(file)
        weight=signature({n:sha256(v.detach().numpy().tobytes()).hexdigest() for n,v in model.state_dict().items()})
    else:
        params=69633
        rows=cases.course()[:cfg["lines"]]
        spec=fit([(ids[s],y) for s,y in rows],"ordered")
        if k=="original":
            assert signature(spec)==p.reference.model()[1]
        weight=signature(spec)
        proof=""
    result=dict(settings=digest(q/"settings.json"),checkpoint=proof,parameters=weight,
            coefficients=params,loss=history)
    store(q/"fit.json",result)


def decision(q,ids,cfg):
    k=cfg["mode"]
    ref=read(q/"fit.json")
    if k in cell.MODES:
        model=restored(q)
        values,delta=evaluate(model,ids,k)
    else:
        rows=cases.course()[:cfg["lines"]]
        spec=fit([(ids[s],y) for s,y in rows],"ordered")
        assert signature(spec)==ref["parameters"]
        model=Charge(spec)
        values=[model.drive(ids[s]) for s in cases.hold()]
        delta=0.
    totals,rows=p.analyse(ids,values)
    return dict(fit=digest(q/"fit.json"),drives=values,batch_check=delta,table=signature(rows),counts=totals)


def receipt(q,d):
    return dict(settings=digest(q/"settings.json"),fit=digest(q/"fit.json"),
          result=digest(q/"result.json"),counts=d["counts"],rows=d["table"])


def main(h,k,i,restart):
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    start=time.monotonic()
    ids=p.tape()
    cfg=setup(k,i,ids)
    q=folder(h,k,i)
    q.mkdir(exist_ok=True)
    if restart:
        assert read(q/"settings.json")==cfg
    else:
        store(q/"settings.json",cfg)
        if not (q/"fit.json").is_file():
            rebuild(q,ids,cfg)
    d=decision(q,ids,cfg)
    if restart:
        assert read(q/"result.json")==d
        store(q/"restart.json",receipt(q,d))
    else:
        store(q/"result.json",d)
    elapsed=time.monotonic()-start
    runtime=q/("repeat.json" if restart else "time.json")
    if not runtime.exists():
        store(runtime,dict(seconds=elapsed,result=digest(q/"result.json")))
    print(k,i,int(restart),d["counts"],d["batch_check"],round(elapsed,1),flush=True)


if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("h",type=Path)
    a.add_argument("k",choices=MODES)
    a.add_argument("i",type=int,choices=range(4))
    a.add_argument("--restart",action="store_true")
    main(**vars(a.parse_args()))
