"""RELEVANCE. Fit the source return on paired and old practice histories only."""
from pathlib import Path
import argparse
import copy
import sys
import time
import torch
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))
from relevance_cell import Context,Return,CHARGES,WORDS,BOUND
from relevance_cases import freeze,sig,VARIANTS,SEED,LESSONS
from relevance_tape import pack
from notepad_train import save,raw_weights,count,setup,assign,weights,atomic,proof,digest,read
from lookback_run import setup as previous,Retina,MODELS,THRESHOLD

LOCK="055284215e2686c1a0ad8b309751e959ad75173c3119dbd623529a85c07a252f"
LR=.004
BETAS=(.9,.98)
BATCH=32
PASSES=24
DECAY=.002
TOTAL=LESSONS*PASSES//BATCH


def folder(h,arm,i):
    return h/("v2relevance"+arm+str(i))


def new(i,v):
    setup("cpu",SEED+i)
    return Context(v)


def optimizer(model):
    return torch.optim.AdamW(model.parameters(),lr=LR,betas=BETAS,weight_decay=DECAY,foreach=False)


def order(i):
    g=torch.Generator().manual_seed(SEED+101+i)
    return torch.stack([torch.randperm(LESSONS,generator=g) for _ in range(PASSES)]).reshape(TOTAL,BATCH)


def conf(arm,i,stamp):
    a=new(i,"instant")
    b=new(i,"lasting")
    assert raw_weights(a)==raw_weights(b)
    return dict(seed=i,arm=arm,prior=sig(stamp),seal=LOCK,batch=BATCH,lessons=LESSONS,
           steps=TOTAL,passes=PASSES,decay=DECAY,betas=list(BETAS),rate=LR,clip=1.,
           bound=BOUND,threshold=THRESHOLD,lexical=WORDS,charges=CHARGES,
           count=count(a),initial=raw_weights(a),order=proof(order(i)),engine=str(torch.__version__),
           code={s:digest(Path(__file__).with_name(s+".py")) for s in
              ("relevance_cell","relevance_tape","relevance_fit","relevance_cases","consult_cell",
               "lookback_run","consultr_cases","notepad_course","notepad_cases","notepad_cell")})


def prepare(root,arm,i):
    _,actor,bank,old,_=previous(root,arm,i)
    work,exam,prior,tag=freeze()
    assert tag==LOCK
    cfg=conf(arm,i,old)
    out=folder(root,arm,i)
    out.mkdir(exist_ok=True)
    save(out/"settings.json",cfg)
    return out,actor,bank,cfg,work,exam,prior


def verify(p,v,cfg):
    r=read(p/"result.json")
    assert r["configuration"]==sig([cfg,v]) and r["trained"]==digest(p/"parameters.f32")
    assert r["repeated"]==10 and r["steps"]==TOTAL and r["training"]==digest(p/"training.json")
    assert digest(p/"restart100.pt")==r["checkpoint"]
    assert r["lesson"]==digest(p.parent/"practice.json")
    return r


def learn(model,optim,data,k,step):
    old,x,ids,label=(t[k] for t in data)
    optim.zero_grad(set_to_none=True)
    logits=model(old,x,ids)
    if step==1:
        assert torch.equal(logits,old)
    good=label>=0
    y=label[good]
    loss=F.cross_entropy(logits[good],y)
    assert torch.isfinite(loss)
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    grad={k:float(p.grad.norm()) for k,p in model.named_parameters()} if step in (1,2,100,110,TOTAL) else {}
    optim.step()
    scores=logits[good].detach().softmax(-1)
    conf,arg=scores.max(-1)
    out=torch.where(conf>=THRESHOLD,arg,2)
    return dict(step=step,size=float(norm),objective=float(loss.detach()),weights=raw_weights(model),
           contacts=len(y),correct=int((y==out).sum()),read=int((y==3).sum()),
           reopened=int(((out==3)&(y==3)).sum()),unsafe=int(((out!=2)&(y==2)).sum()),grad=grad)


def study(out,variant,cfg,data):
    p=out/variant
    p.mkdir(exist_ok=True)
    if (p/"result.json").is_file():
        return verify(p,variant,cfg)
    t=time.monotonic()
    key=sig([cfg,variant])
    i=cfg["seed"]
    model=new(i,variant)
    assert raw_weights(model)==cfg["initial"]
    optim=optimizer(model)
    steps=order(i)
    trail=[]
    path=p/"restart100.pt"
    for j in range(1,111):
        trail.append(learn(model,optim,data,steps[j-1],j))
        if j==100 and not path.exists():
            obj=dict(net=model.state_dict(),optimizer=optim.state_dict(),step=j,recipe=key,
                    rng=torch.get_rng_state())
            atomic(path,lambda f:torch.save(obj,f))
    assert trail[0]["grad"]["drive.weight"]==0 and trail[0]["grad"]["destination.weight"]>0
    assert trail[1]["grad"]["drive.weight"]>0 and trail[1]["grad"]["lexicon.weight"]>0
    replica=new(i,variant)
    other=optimizer(replica)
    pack0=torch.load(path,map_location="cpu",weights_only=True)
    assert (pack0["recipe"],pack0["step"])==(key,100)
    replica.load_state_dict(pack0["net"])
    other.load_state_dict(pack0["optimizer"])
    torch.set_rng_state(pack0["rng"])
    assert raw_weights(replica)==trail[99]["weights"]
    for j in range(101,111):
        assert learn(replica,other,data,steps[j-1],j)==trail[j-1]
    assert raw_weights(replica)==raw_weights(model)
    for j in range(111,TOTAL+1):
        trail.append(learn(replica,other,data,steps[j-1],j))
        if j%384==0:
            print(variant,i,j,round(trail[-1]["objective"],4),round(time.monotonic()-t,1),flush=True)
    save(p/"training.json",trail)
    dest=p/"parameters.f32"
    if not dest.is_file():
        weights(dest,replica)
    assert digest(dest)==raw_weights(replica)==trail[-1]["weights"]
    save(p/"result.json",dict(configuration=key,trained=digest(dest),training=digest(p/"training.json"),
            lesson=digest(out/"practice.json"),checkpoint=digest(path),ten=sig(trail[100:110]),
            repeated=10,steps=TOTAL,seconds=time.monotonic()-t))
    return verify(p,variant,cfg)


def train(root,arm,i):
    out,actor,bank,cfg,work,_,_=prepare(root,arm,i)
    if not (out/"result.json").exists():
        t=time.monotonic()
        initial=raw_weights(actor.net.region)
        data,receipt=pack(actor,bank,work)
        save(out/"practice.json",receipt)
        print(arm,i,cfg["count"],receipt["routes"],round(time.monotonic()-t,1),flush=True)
        for v in VARIANTS[::1 if i%2 else -1]:
            study(out,v,cfg,data)
            assert raw_weights(actor.net.region)==initial and [proof(x) for x in data]==receipt["spec"]
    save(out/"result.json",{v:sig(verify(out/v,v,cfg)) for v in VARIANTS})


def load_actor(root,arm,i,variant):
    out,actor,bank,cfg,_,exam,prior=prepare(root,arm,i)
    loc=out/variant
    trained=verify(loc,variant,cfg)
    model=new(i,variant)
    assign(loc/"parameters.f32",model)
    assert raw_weights(model)==trained["trained"]
    desk=copy.copy(actor.desk)
    desk.net=Return(actor.net,model).eval().requires_grad_(False)
    return loc,Retina(desk,True),bank,cfg,trained,exam,prior


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("arm",choices=MODELS)
    cli.add_argument("seed",type=int,choices=(1,2,3))
    a=cli.parse_args()
    train(a.root,a.arm,a.seed)
