"""No optimizer. Check actual first teaching currents on each private parent."""
from hashlib import sha256
from pathlib import Path
import argparse
import sys
import time
import json
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import orchard_train as trial
import spindle_train as old
from refrain_load import fitted
from spindle_cases import lock as mark


def inspect(root,family,seed):
    trial.setup("cpu",94517+seed)
    stream,foils,data=trial.inputs(root,seed,"cpu")
    assert data["test"]==mark()
    x,y=trial.piece(stream,1)
    amount=256
    contrast=foils[1:amount+1]
    assert (contrast!=0).any()
    sample=x[(0,7,8,3),:amount].contiguous()
    targets=y[(0,7,8,3),:amount].contiguous()
    totals=[]
    for mode in trial.MODES if family=="balladlarge" else ("bare",):
        start=time.monotonic()
        trial.setup("cpu",94517+seed)
        folder=root/("v2refrainfit"+mode+family+str(seed))
        path=folder/"parameters.f32"
        reader,_,p=fitted(root,family+str(seed),mode)
        model=trial.parent(family,seed,path,p["sha256"],mode,False)
        with torch.no_grad():
            first,ref=reader.net(sample)
        current,live=model(sample)
        assert torch.equal(current,first)
        assert len(ref)==len(live)
        assert all(torch.equal(x,y) for a,b in zip(ref,live,strict=True)
                   for x,y in zip(a,b,strict=True))
        change=stream[:,:257].clone()
        change[:,:256]^=0xf000
        copy,_=trial.piece(change,1)
        assert torch.equal(copy,x)
        with torch.no_grad():
            hidden,seen=model(copy[(0,7,8,3),:amount].contiguous())
        assert torch.equal(hidden,current)
        assert all(torch.equal(x,y) for a,b in zip(seen,live,strict=True)
                   for x,y in zip(a,b,strict=True))
        del reader,ref,first,hidden,seen
        plain,stat1=trial.purpose(current,targets,"plain",contrast)
        baseline,stat2=old.purpose(current,targets)
        assert torch.equal(plain,baseline) and torch.equal(stat1,stat2)
        cost,counters=trial.purpose(current,targets,"rival",contrast)
        assert torch.equal(stat1,counters) and torch.isfinite(cost) and cost>=plain
        inactive,_=trial.purpose(current,targets,"rival",contrast*0)
        assert torch.equal(inactive,plain)
        dl=torch.autograd.grad(cost-plain,current,retain_graph=True)[0]
        assert not dl[:3].count_nonzero() and not dl[3,contrast==0].count_nonzero()
        assert dl[3].count_nonzero()>0
        del baseline,inactive,stat1,stat2,dl
        cost.backward()
        size=trial.count(model)
        grad=float(torch.nn.utils.clip_grad_norm_(model.parameters(),1.))
        assert 0<grad<1.e5
        assert torch.isfinite(current).all() and torch.isfinite(cost)
        state=sum(a.numel() for t in live for a in t)//len(sample)
        value=dict(family=family,seed=seed,mode=mode,state=state,net=size,loss=float(cost.detach()),
                   before_clip=grad,rivals=int(contrast.count_nonzero()),plain=float(plain.detach()),initial=sha256(current.detach().numpy().tobytes()).hexdigest(),
                   exact=True,training_updates=0,initial_weights=p["sha256"],lessons=data["sha256"],
                   seconds=time.monotonic()-start)
        print(mode,seed,size,state,grad,value["loss"],flush=True)
        totals.append(value)
        del current,model,live,cost,counters,plain
    return totals


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("--seed",type=int,choices=(1,2,3),required=True)
    a=cli.parse_args()
    target=a.root/("v2orchardcontrol"+str(a.seed))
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
