"""No optimizer. Check actual first teaching currents on each private parent."""
from hashlib import sha256
from pathlib import Path
import argparse
import sys
import time
import json
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import refrain_train as trial
from refrain_cases import mark


def inspect(root,family,seed):
    trial.setup("cpu",94517+seed)
    path,=root.glob("v2workspace*/"+family+str(seed)+".f32")
    info=json.loads(path.with_suffix(".json").read_bytes())
    p=info["progress"][-1]
    assert p["kind"]=="finished" and p["sha256"]==trial.digest(path)
    stream,data=trial.inputs(root,seed,"cpu")
    assert data["test"]==mark()
    x,y=trial.piece(stream,1)
    sample=x[(0,7,8,9),:64].contiguous()
    targets=y[(0,7,8,9),:64].contiguous()
    totals=[]
    first=None
    for mode in trial.MODES if family=="balladlarge" else ("bare",):
        start=time.monotonic()
        trial.setup("cpu",94517+seed)
        model,base=trial.parent(family,seed,path,p["sha256"],mode,False)
        del base
        current,live=model(sample)
        cost,counters=trial.purpose(current,targets)
        cost.backward()
        size=trial.count(model)
        grad=float(torch.nn.utils.clip_grad_norm_(model.parameters(),1.))
        assert 0<grad<1.e5
        assert torch.isfinite(current).all() and torch.isfinite(cost)
        if first is None:
            first=current.detach().clone()
        assert torch.equal(current,first)
        state=sum(a.numel() for t in live for a in t)//len(sample)
        value=dict(family=family,seed=seed,mode=mode,state=state,net=size,loss=float(cost.detach()),
                   before_clip=grad,initial=sha256(current.detach().numpy().tobytes()).hexdigest(),
                   exact=True,training_updates=0,initial_weights=p["sha256"],lessons=data["sha256"],
                   seconds=time.monotonic()-start)
        print(mode,seed,size,state,grad,value["loss"],flush=True)
        totals.append(value)
        del current,model,live,cost,counters
    return totals


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("--seed",type=int,choices=(1,2,3),required=True)
    a=cli.parse_args()
    target=a.root/("v2refraincontrol"+str(a.seed))
    target.mkdir(exist_ok=True)
    for f in trial.FAMILIES:
        out=target/(f+".json")
        if out.exists():
            prior=json.loads(out.read_bytes())
            assert prior["code"]==trial.sources()
            assert prior["script"]==trial.digest(Path(__file__))
            continue
        rows=inspect(a.root,f,a.seed)
        trial.store(out,dict(rows=rows,code=trial.sources(),script=trial.digest(Path(__file__))))
