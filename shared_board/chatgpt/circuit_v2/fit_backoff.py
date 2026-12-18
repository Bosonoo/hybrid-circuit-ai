"""Learn the conditional chance of another physical key producing a match."""
import argparse
from dataclasses import asdict,replace
import hashlib
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
from torch.nn import functional as F
import assembly
from backoff import Backoff,Recovery,polarization
import checkpoint as ck
import contract as io
from fit_mature import parent_check
from join_union import neutral
from reflect import Reflect
from trainer import now
from visit_full import fp,write,read


TRAIN=(.04,.10)
RATES=(TRAIN,(.01,.10),(.08,.10),(.04,.20))
DEPTH=6
LR=.03
BATCH=256


def trials(g,n,rates=TRAIN):
    fixed,slip=rates
    persistent=torch.rand(n,1,generator=g)<fixed
    transient=torch.rand(n,DEPTH,generator=g)<slip
    success=~(persistent|transient)
    # Each trial ends at the first successful attempt. The predicted
    # success always refers to the action AFTER the input voltage.
    alive=torch.ones(n,dtype=torch.bool)
    p=torch.zeros(n)
    charge=[]
    mask=[]
    for good in success.T:
        charge.append(p)
        mask.append(alive)
        p=polarization(p,~good,good)
        alive=alive&~good
    return torch.stack(charge,1),torch.stack(mask,1),success


def train_step(model,opt,rng):
    x,active,result=trials(rng,BATCH)
    inp=x[active][:,None]
    predicted=model(inp).flatten()
    reference=result[active].float()
    loss=F.binary_cross_entropy_with_logits(predicted,reference)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    return dict(loss=loss.item(),norm=norm.item(),n=len(reference),
          target=hashlib.sha256(torch.stack((inp.flatten(),reference)).numpy().tobytes()).hexdigest(),
          positive=int(result[active].sum()),proposed=int((predicted>=0.).sum()))


@torch.no_grad()
def assess(model,seed):
    samples=[]
    steps=(1.-torch.tensor(.5).pow(torch.arange(DEPTH)))[:,None]
    q=model(steps).flatten().sigmoid()
    for rates in RATES:
        g=torch.Generator().manual_seed(18031009+seed)
        x,mask,success=trials(g,4096,rates)
        assert torch.all(x[mask]==steps.T.expand_as(x)[mask])
        issued=(q>=.5).long().cumprod(0).bool()[None]&mask
        good=int((success&issued).sum())
        counts=mask.sum(0)
        actual=(success&mask).sum(0)
        total=int(counts.sum())
        samples.append(dict(persistent=rates[0],temporary=rates[1],n=4096,
                issued=int(issued.sum()),success=good,failed_attempts=int(issued.sum())-good,
                all_issued=total,all_success=int(actual.sum()),all_failed=total-int(actual.sum()),
                counts=counts.tolist(),targets=actual.tolist(),
                observed=(actual/counts.clamp_min(1)).tolist(),prediction=q.tolist(),
                brier=float(((success.float()-q[None]).square()*mask).sum()/total)))
    return samples


def save_state(model,opt,g,seed,step):
    return dict(weights=model.state_dict(),optimizer=opt.state_dict(),rng=g.get_state(),
                seed=seed,step=step,rate=LR,depth=DEPTH,batch=BATCH,errors=TRAIN)


def verify(item):
    here=ck.locate(item)
    if hashlib.sha256(here.read_bytes()).hexdigest()!=fp(item):
        raise ValueError("Snapshot digest mismatch")
    d=read(item,"cpu")
    ck.initialise(d["seed"])
    assert d["step"]==500 and (d["rate"],d["depth"],d["batch"],d["errors"])==(LR,DEPTH,BATCH,TRAIN)
    m=Recovery()
    m.load_state_dict(d["weights"])
    o=torch.optim.Adam(m.parameters(),lr=LR)
    o.load_state_dict(d["optimizer"])
    g=torch.Generator().set_state(d["rng"])
    history=[train_step(m,o,g) for _ in range(10)]
    then=save_state(m,o,g,d["seed"],510)
    ref=ck.reference(here.with_name("trial510.pt"))
    if hashlib.sha256(ck.locate(ref).read_bytes()).hexdigest()!=fp(ref):
        raise ValueError("Replay reference digest mismatch")
    gap=ck.differences(dict(**then,events=history),read(ref,"cpu"))
    assert gap==0.
    return dict(start=500,end=510,gap=gap,passed=True)


def fit(a):
    base=parent_check(a.checkpoint,"reflect.json")
    origin,saved=assembly.load(a.checkpoint,"cpu")
    assert type(origin) is Reflect
    cfg=replace(io.Config(**saved["config"]),stage="rehearse_backoff")
    net=assembly.architecture(cfg.stage)(cfg.seed)
    assert type(net) is Backoff
    src=ck.source()
    for key in ("reflect","mirror","mirror_edge","contact_time","scribe","scriber","keystroke","rejoin"):
        assert saved["sources"][key+".py"]==src[key+".py"]
    extra,foreign=net.load_state_dict(saved["model"],strict=False)
    assert set(extra)=={"recovery.fit.weight","recovery.fit.bias"} and not foreign
    net.core.refresh()
    net.eval()
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    info=dict(seed=cfg.seed,stage=cfg.stage,source=base["sha256"],checkpoint_parent=a.checkpoint,
              device="cpu",steps=1000,usd=0,os_input=False,origin=18011003+cfg.seed,exam=18031009+cfg.seed,
              errors=TRAIN,depth=DEPTH,rate=LR,batch=BATCH,fit_parameters=3)
    ck.record(folder/"settings.json",dict(**info,at=now(),sources=src,config=asdict(cfg)))
    head=net.recovery
    o=torch.optim.Adam(head.parameters(),lr=LR)
    g=torch.Generator().manual_seed(info["origin"])
    history=[]
    exposure=0
    for j in range(1,1001):
        train=train_step(head,o,g)
        exposure+=train["n"]
        ck.log(folder/"retry.jsonl",dict(step=j,**train))
        if j==500:
            item=write(folder,"trial500",save_state(head,o,g,cfg.seed,j))
        if 500<j<=510:
            history.append(train)
        if j==510:
            write(folder,"trial510",dict(**save_state(head,o,g,cfg.seed,j),events=history))
    replay=verify(item)
    write(folder,"trial1000",save_state(head,o,g,cfg.seed,1000))
    rates=assess(head,cfg.seed)
    with torch.no_grad():
        live=net.initial(2)
        obs=neutral(live)
        out,q,packet=net.tick(obs,live)
        delta=ck.differences((out,q[:-1],packet),origin.tick(obs,origin.initial(2)))
        assert delta==0. and not q.mismatch.any()
        path=write(folder,"u001000",dict(saved,config=asdict(cfg),stamp=cfg.stamp(),model=net.state_dict(),
                              sources=src,assembly=info))
        again,d=assembly.load(path,"cpu")
        assert all(torch.equal(x,d["model"][k]) for k,x in saved["model"].items())
        assert ck.differences(again.tick(obs,again.initial(2)),(out,q,packet))==0.
        dims=net.dimensions(live)
        assert dims["additions"]==base["dimensions"]["additions"]+3
        assert sum(dims["state"].values())==sum(base["dimensions"]["state"].values())+1
        ck.record(folder/"backoff.json",dict(**info,checkpoint=path,sha256=fp(path),dimensions=dims,
                  likelihood=rates,exposure=exposure,neutral=delta,verified=True,replay=replay,
                  coefficients=torch.cat([x.flatten() for x in head.parameters()]).tolist()))
    print(path,exposure,rates[0]["prediction"],replay,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint")
    p.add_argument("--name")
    p.add_argument("--verify")
    a=p.parse_args()
    if a.verify:
        print(verify(a.verify))
    elif a.checkpoint and a.name:
        fit(a)
    else:
        p.error("supply --verify or both --checkpoint and --name")
