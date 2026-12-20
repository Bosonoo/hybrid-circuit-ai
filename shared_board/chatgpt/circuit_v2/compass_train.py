"""COMPASS. Matched predicted-current outlets on one frozen DISTRICTR transition."""
import argparse
import copy
from pathlib import Path
import io
import time
import sys
import numpy as np
import torch
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))
import districtr_run as old
from book_train import setup,weights,assign,arc,digest,store,signature,count,atomic
from quarters_train import raw_weights
from frieze_fit import receipt
from caravan_train import load
from compass_cell import Pathway,tick,MODES,PARENTS,TEMP,SOFT
from compass_world import make,Display,seal,d,PRACTICE,HELD

INITIAL=7482689
STEPS=1600
BATCH=48


def parent(root,arm,i):
    p=old.directory(root,arm,i)
    net=old.build(arm,i)
    cfg=load(p/"settings.json")
    assert cfg==old.settings(arm,i,net)
    rec=load(p/"result.json")
    state=torch.load(p/"save1600.pt",map_location="cpu",weights_only=True)
    assert state["step"]==1600 and state["plan"]==signature(cfg)==rec["plan"]
    net.load_state_dict(state["model"])
    assert old.compare(net)==rec["history"][-1]["weights"] and state["restart"]["exact"]
    return net.eval().requires_grad_(False),dict(parent=old.compare(net),config=signature(cfg),
                cells=net.width,weights=old.size(net))


def new(i):
    torch.manual_seed(INITIAL+i)
    return Pathway()


def config(ref,arm,i):
    return dict(arm=arm,seed=i,**ref,held=HELD,practice=PRACTICE,initial=INITIAL,blank=raw_weights(new(i)),
        count=count(new(i)),extra=6,engine=str(torch.__version__),speed=.003,warm=80,clip=1.,
        batch=BATCH,steps=STEPS,ab=[.9,.98],wd=.02,drive=3.,contact=1.,positive=12.,
        control=1.,buttons=1.,binding=.5,temp=TEMP,soft=SOFT,panels=seal(),
        code={k:receipt(k) for k in ("compass_train","compass_world","compass_cell",
             "district_cell","district_world","districtr_run","book_train")})


def optimize(net):
    return torch.optim.AdamW(net.parameters(),lr=.003,betas=(.9,.98),weight_decay=.02,foreach=False)


@torch.no_grad()
def opening(core,matrix,world):
    cam=Display(world)
    state=core.initial(cam.n),torch.zeros(cam.n,6)
    while cam.t<cam.length:
        rgb=cam.frame()
        if not np.any(rgb[:,:,:,0]):
            break
        action,state,branch,_=tick(core,None,"base",state,rgb,matrix)
        assert branch is None
        cam.apply(action.numpy())
    assert cam.t==cam.horizon
    return cam,state


def update(core,matrix,net,mode,opt,k,cam,state):
    opt.zero_grad(set_to_none=True)
    opt.param_groups[0]["lr"]=arc(k,STEPS,.003,80)
    observations=[]
    goals=[]
    moves=[]
    for j in range(d.TALK):
        action,state,z,identity=tick(core,net,mode,state,cam.frame(),matrix)
        y,raw,labels,side,on=z
        targets=cam.targets_for_loss()
        observations.append((action,raw,labels,side,on))
        goals.append(targets)
        moves.append(action.detach().numpy())
        cam.apply(moves[-1])
    action,raw,labels,side,on=map(torch.stack,zip(*observations))
    desired,push,permitted,seen,truth,legends=(torch.from_numpy(np.stack(g)) for g in zip(*goals))
    correct=side.argmax(2)==truth
    # Teacher pressures only train on reachable, correctly selected keys.
    # Errors of selection receive their own binding and glyph supervision.
    mask=(correct&permitted)|~permitted
    wanted=action[:,:,:2]-desired
    move=F.smooth_l1_loss(wanted[mask],torch.zeros_like(wanted[mask]),beta=.22)
    sure=correct&permitted
    push_loss=F.binary_cross_entropy_with_logits(raw[:,:,2][sure],push[sure],pos_weight=torch.tensor(12.))
    allow=F.binary_cross_entropy_with_logits(on,permitted.float())
    glyph=F.cross_entropy(labels[seen].reshape(-1,6),legends[seen].flatten())
    bind=F.cross_entropy(side[permitted],truth[permitted])
    loss=3.*move+push_loss+allow+glyph+.5*bind
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    return dict(step=k,loss=loss.item(),drive=move.item(),press=push_loss.item(),control=allow.item(),
         glyph=glyph.item(),binding=bind.item(),gradient=float(norm),n=int(permitted.sum()),
         right=int(sure.sum()),presses=int(push[sure].sum()),digest=raw_weights(net),
         trace=old.sha256(np.stack(moves).tobytes()).hexdigest())


def folder(root,arm,seed):
    return root/("v2compassfit"+arm+str(seed))


def fit(root,arm,seed):
    setup("cpu",INITIAL+seed)
    core,ref=parent(root,arm,seed)
    matrix=core.matrix()
    cfg=config(ref,arm,seed)
    p=folder(root,arm,seed)
    p.mkdir(exist_ok=True)
    if not (p/"settings.json").exists():
        store(p/"settings.json",cfg)
    assert load(p/"settings.json")==cfg
    if (p/"result.json").exists():
        assert load(p/"result.json")["config"]==signature(cfg)
        return
    nets={m:new(seed) for m in MODES}
    opts={m:optimize(net) for m,net in nets.items()}
    history=[]
    t=time.monotonic()
    times={m:0. for m in nets}
    exact=[]
    for k in range(1,STEPS+1):
        world=make("practice",seed,k)
        cam,state=opening(core,matrix,world)
        row=dict(step=k,scene=d.proof(world))
        for m,net in nets.items():
            t0=time.monotonic()
            row[m]=update(core,matrix,net,m,opts[m],k,copy.deepcopy(cam),state)
            times[m]+=time.monotonic()-t0
            if 100<k<=110:
                duplicate=update(core,matrix,twins[m],m,others[m],k,copy.deepcopy(cam),state)
                assert duplicate==row[m]
                for a,b in zip(net.parameters(),twins[m].parameters(),strict=True):
                    assert torch.equal(a,b)
                    x,y=opts[m].state[a],others[m].state[b]
                    assert set(x)==set(y) and all(torch.equal(x[j],y[j]) for j in x)
        history.append(row)
        if k==100:
            buf=io.BytesIO()
            torch.save({m:(v.state_dict(),opts[m].state_dict()) for m,v in nets.items()},buf)
            buf.seek(0)
            saved=torch.load(buf,map_location="cpu",weights_only=True)
            twins={m:new(seed) for m in nets}
            others={m:optimize(v) for m,v in twins.items()}
            for m in nets:
                twins[m].load_state_dict(saved[m][0])
                others[m].load_state_dict(saved[m][1])
        if 100<k<=110:
            exact.append(k)
        if k in (1,110,400,800,1200,1600):
            print(arm,seed,k,*(round(row[m]["loss"],4) for m in nets),round(time.monotonic()-t,2),flush=True)
    assert exact==list(range(101,111)) and old.compare(core)==ref["parent"]
    for m,net in nets.items():
        name=p/(m+".f32")
        if not name.exists():
            weights(name,net)
        assert digest(name)==history[-1][m]["digest"]
    store(p/"result.json",dict(config=signature(cfg),times=times,seconds=time.monotonic()-t,
         history=history,restart=exact))


def restore(root,arm,seed):
    setup("cpu",INITIAL+seed)
    core,ref=parent(root,arm,seed)
    cfg=config(ref,arm,seed)
    p=folder(root,arm,seed)
    assert load(p/"settings.json")==cfg
    record=load(p/"result.json")
    assert record["config"]==signature(cfg) and record["restart"]==list(range(101,111))
    nets={}
    for m in MODES:
        nets[m]=new(seed)
        assign(p/(m+".f32"),nets[m])
        assert raw_weights(nets[m])==record["history"][-1][m]["digest"]
        nets[m].eval().requires_grad_(False)
    return core,nets,cfg


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("arm",choices=PARENTS)
    cli.add_argument("seed",type=int,choices=(1,2,3))
    fit(**vars(cli.parse_args()))
