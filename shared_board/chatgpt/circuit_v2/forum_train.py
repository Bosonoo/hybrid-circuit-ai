"""Train the conductance addition on the existing, unaltered moving hand."""
import argparse
import time
from pathlib import Path
import sys
import torch
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))
from forum_cell import Forum,KINDS,ENGINE,WIDTH,sense,taps
from forum_world import lock,make,Display,d,SEED
from truepoint_run import PARENTS,school
from book_train import digest,store,signature,arc,atomic,count,weights,assign
from quarters_train import raw_weights
from frieze_fit import receipt

BATCH=48
STEPS=1600
SAVE=(100,400,800,1200,1600)
LOCK="63973e4b8e912f5a4a42da5393208737c4ff071e6065dc0d3bb09d07a8c6753d"


def config(ref,motor,seed):
    scenes=lock()
    assert signature(scenes)==LOCK
    return dict(prior=signature(ref),body=ref["parent"],hand=motor,arm=ref["arm"],seed=seed,
       steps=STEPS,batch=BATCH,base=ENGINE,held=SEED,scenes=scenes,
       count=11360,width=WIDTH,rate=.003,warm=80,ab=[.9,.98],wd=.02,clip=1.,
       engine=str(torch.__version__),groups=4,fast=12,slow=8,axis=[-.5,-3.],
       sources={k:receipt(k) for k in ("forum_cell","forum_world","forum_train","truepoint_run",
          "district_world","district_cell","compass_train","compass_cell","compass_world","book_train")})


def folder(root,arm,i):
    return root/("v2forumfit"+arm+str(i))


def prior(root,arm,i):
    core,hands,old=school.restore(root,arm,i)
    expected=raw_weights(hands["held"])
    cfg=config(old,expected,i)
    return core,hands["held"],cfg


def addition(seed,kind):
    torch.manual_seed(ENGINE+seed)
    return Forum(kind)


def optimizer(net):
    return torch.optim.AdamW(net.parameters(),lr=.003,betas=(.9,.98),weight_decay=.02,foreach=False)


@torch.no_grad()
def course(world,core,w):
    # Until visible buttons appear, no command depends on the new coefficients.
    # Produce that prefix once from its actual pixels for both candidates.
    env=Display(world)
    v=core.initial(env.n)
    stream=[]
    while env.t<env.length:
        light,uv,action,v,answer=sense(core,w,env.frame(),v)
        stream.append(taps(light,v,answer))
        if uv is not None:
            break
        env.apply(action.numpy())
    assert env.t==env.horizon and len(stream)==env.horizon+1
    return torch.stack(stream),answer


def step(net,opt,k,inputs,y):
    rate=arc(k,STEPS,.003,80)
    opt.param_groups[0]["lr"]=rate
    opt.zero_grad(set_to_none=True)
    result,_=net.sequence(*inputs)
    if k==1:
        assert torch.equal(result,inputs[1])
    cost=F.cross_entropy(result,y)
    cost.backward()
    norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
    if k==1:
        assert net.gain.weight.grad.abs().sum()>0 and net.drive.grad.abs().sum()==0
    if k==2:
        assert net.drive.grad.abs().sum()>0 and net.echo.grad.abs().sum()>0
    opt.step()
    return dict(rate=rate,cost=float(cost.detach()),right=int((result.argmax(1)==y).sum()),
            grad=float(norm),sha=raw_weights(net))


def identical(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(identical(a[k],b[k]) for k in a)
    if isinstance(a,(tuple,list)):
        return len(a)==len(b) and all(identical(v,w) for v,w in zip(a,b))
    if torch.is_tensor(a):
        return torch.equal(a,b)
    return a==b


def fit(root,arm,seed,stop=STEPS):
    start=time.monotonic()
    core,hand,cfg=prior(root,arm,seed)
    matrix=core.matrix()
    dst=folder(root,arm,seed)
    dst.mkdir(exist_ok=True)
    nets={k:addition(seed,k) for k in KINDS}
    assert len({raw_weights(v) for v in nets.values()})==1
    assert all(count(v)==cfg["count"] for v in nets.values())
    cfg.update(initial=raw_weights(nets["local"]))
    if not (dst/"settings.json").exists():
        store(dst/"settings.json",cfg)
    assert school.load(dst/"settings.json")==cfg
    if (dst/"result.json").exists():
        assert school.load(dst/"result.json")["config"]==signature(cfg)
        return
    opts={k:optimizer(v) for k,v in nets.items()}
    def restore(k):
        file=dst/f"save{k}.pt"
        item=torch.load(file,map_location="cpu",weights_only=True)
        assert item["step"]==k and item["config"]==signature(cfg)
        for kind,net in nets.items():
            mod,op=item["copies"][kind]
            net.load_state_dict(mod)
            opts[kind].load_state_dict(op)
            assert raw_weights(net)==item["rows"][-1][kind]["sha"]
        torch.set_rng_state(item["rng"])
        return item
    def one(k):
        world=make("practice",seed,k)
        obs=course(world,core,matrix)
        y=torch.from_numpy(world["answer"])
        assert len(y)==BATCH
        row=dict(step=k,frames=len(obs[0]),scene=d.proof(world),
                 old=int((obs[1].argmax(1)==y).sum()))
        for mode,net in nets.items():
            row[mode]=step(net,opts[mode],k,obs,y)
        return row
    old=max([j for j in SAVE if (dst/f"save{j}.pt").is_file()] or [0])
    if old:
        item=restore(old)
        rows,elapsed,repeat=item["rows"],item["seconds"],item["repeat"]
    else:
        rows,elapsed,repeat=[],0.,[]
    assert len(rows)==old and old<=stop
    t=time.monotonic()
    for k in range(old+1,stop+1):
        rows.append(one(k))
        if k==110:
            from copy import deepcopy
            snapshots=deepcopy({m:(net.state_dict(),opts[m].state_dict()) for m,net in nets.items()})
            assert restore(100)["rows"]==rows[:100]
            for j in range(101,111):
                assert rows[j-1]==one(j)
                repeat.append(j)
            assert all(identical(snapshots[m],(net.state_dict(),opts[m].state_dict())) for m,net in nets.items())
        if k in SAVE:
            snap=dict(step=k,config=signature(cfg),rng=torch.get_rng_state(),rows=rows,repeat=repeat,
                seconds=elapsed+time.monotonic()-t,
                copies={m:(v.state_dict(),opts[m].state_dict()) for m,v in nets.items()})
            atomic(dst/f"save{k}.pt",lambda file:torch.save(snap,file))
        if k in (1,110) or k%100==0:
            print(arm,seed,k,round(elapsed+time.monotonic()-t,1),rows[-1]["old"],
                  *[rows[-1][m]["right"] for m in nets],flush=True)
    if stop<STEPS:
        return
    assert repeat==list(range(101,111)) and school.old.compare(core)==cfg["body"]
    assert raw_weights(hand)==cfg["hand"] and len(rows)==STEPS
    for m,net in nets.items():
        file=dst/(m+".f32")
        if not file.exists():
            weights(file,net)
        assert digest(file)==rows[-1][m]["sha"]
    store(dst/"result.json",dict(config=signature(cfg),rows=rows,repeat=repeat,
             seconds=elapsed+time.monotonic()-t,current=time.monotonic()-start))


def load_all(root,arm,i):
    core,hand,cfg=prior(root,arm,i)
    nets={k:addition(i,k) for k in KINDS}
    cfg.update(initial=raw_weights(nets["local"]))
    p=folder(root,arm,i)
    result=school.load(p/"result.json")
    assert cfg==school.load(p/"settings.json") and result["config"]==signature(cfg)
    assert result["repeat"]==list(range(101,111)) and len(result["rows"])==STEPS
    for mode,v in nets.items():
        assign(p/(mode+".f32"),v)
        assert raw_weights(v)==result["rows"][-1][mode]["sha"]
        v.eval().requires_grad_(False)
    return core,hand,nets,cfg


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("arm",choices=PARENTS)
    cli.add_argument("seed",type=int,choices=(1,2,3))
    cli.add_argument("--stop",type=int,choices=SAVE,default=STEPS)
    fit(**vars(cli.parse_args()))
