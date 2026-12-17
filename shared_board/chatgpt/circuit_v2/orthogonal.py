"""V2ORTH. Same 404 live currents, same labels. One centred ridge solve.

Pair validation on the last two practice groups, then refit on all eight.
No direct spatial input to the deployed layer. This CLI fits the tip only.
"""
from pathlib import Path
import sys
import argparse
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
from torch.nn import functional as F
import assembly
import checkpoint as ck
from pen import Pen
from trainer import now
from visit_full import fp,read,write

L2=.01


def fit(x,y):
    a,b=x.double(),y.double()
    centre=a.mean(0)
    aim=b.mean(0)
    a=a-centre
    lhs=a.T @ a+L2*torch.eye(a.size(1),dtype=a.dtype)
    w=torch.linalg.solve(lhs,a.T @ (b-aim))
    bias=aim-centre @ w
    return w.T.float(),bias.float()


def scores(z,y):
    assert z.isfinite().all()
    angle=torch.rad2deg(F.cosine_similarity(z,y).clamp(-1,1).acos())
    return dict(n=len(z),mean_angle=float(angle.mean()),median=float(angle.median()),
                over10=int((angle>10.).sum()),loss=float(F.mse_loss(z,y)))


@torch.no_grad()
def train(a):
    start=time.perf_counter()
    model,d=assembly.load(a.checkpoint,"cpu")
    assert type(model) is Pen and d["step"]==250
    tr=d["traces"]
    archive=tr["observations"]
    assert fp(archive)==tr["digest"]
    data=read(archive,"cpu")
    assert data["digest"]==fp(tr["parent"]) and data["checkpoint"]==tr["parent"]
    assert d["config"]==data["config"] and data["seed"]==model.core.seed
    fresh=ck.source()
    for key in ("pen.py","turn.py","pen_fit.py","ink_board.py","ink_test.py","weave.py","sensor.py","contract.py"):
        assert data["sources"][key]==fresh[key]==d["sources"][key],key
    x=2.*data["observations"][:,:404]-1.
    local=data["observations"][:,404:]
    local=local/local.norm(dim=1,keepdim=True).clamp_min(1.)
    y=data["intent"]
    assert x.shape[1]==404 and local.shape==y.shape and y.shape==(len(x),2)
    logs=data["logs"]
    assert [r["group"] for r in logs]==list(range(8)) and sum(r["targets"] for r in logs)==len(x)
    cut=sum(r["targets"] for r in logs[:6])
    seed=model.core.seed
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    ck.record(folder/"settings.json",dict(seed=seed,checkpoint=a.checkpoint,sha256=fp(a.checkpoint),
        device="cpu",sources=fresh,at=now(),os_input=False,usd=0,updates=0,solves=1,validation_solves=2,
        validation_at=cut,ridge=L2,archived=archive,observation_hash=tr["digest"],stage="orthogonal"))
    holdout={}
    for label,features in (("layer4",x),("optical",local)):
        estimate=F.linear(features[cut:],*fit(features[:cut],y[:cut]))
        holdout[label]=scores(estimate,y[cut:])
    first=scores(model.tip(x),y)
    weight,bias=fit(x,y)
    model.tip.weight.copy_(weight)
    model.tip.bias.copy_(bias)
    last=scores(model.tip(x),y)
    for key,value in model.state_dict().items():
        if not key.startswith("tip."):
            assert torch.equal(value,d["model"][key]),key
    doc=dict(d,model=model.state_dict(),optimizer={},scheduler={},sources=fresh,random=ck.rng("cpu"),
        traces=dict(parent=a.checkpoint,digest=tr["digest"],observations=archive,ridge=L2,
                    calibration="layer4",solves=1,updates=0,holdout=holdout))
    pt=write(folder,"u000250",doc)
    check,loaded=assembly.load(pt,"cpu")
    assert ck.differences(model.state_dict(),check.state_dict())==0.
    for key in ("ctx","scene","stream_position"):
        assert ck.differences(loaded[key],data.get(key,d[key]))==0.
    for r in logs:
        ck.log(folder/"observations.jsonl",dict(r,reused=True))
    ck.record(folder/"summary.json",dict(seed=seed,stage="orthogonal",step=250,through=250,inherited=True,
        n=len(x),checkpoint=pt,fitted=810,episodes=sum(r["n"] for r in logs),
        layouts=sum(r["layouts"] for r in logs),per_stream=d["stream_position"],
        exposure=sum(r["n"]*r["steps"] for r in logs),seconds=0.,solves=1,updates=0,
        archived=archive,reused=True,elapsed=time.perf_counter()-start,first=first,last=last,holdout=holdout,
        verified=True,dimensions=model.dimensions(model.initial(1)),usd=0))
    print(pt,first["mean_angle"],last["mean_angle"],holdout,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--checkpoint",required=True)
    cli.add_argument("--name",required=True)
    train(cli.parse_args())
