"""Learn when to consult a submitted note. Only two gates fit on the old writer."""
from pathlib import Path
import argparse
import copy
import sys
import time
import torch
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))
import selfread_run as parent
from hesitate_cases import freeze,sig,VARIANTS,SEED
from hesitate_cell import Compass,Signal,attach
from hesitate_tape import build
from notepad_train import save,raw_weights,count,setup,assign,weights,atomic,proof,digest,read

LOCK="0fbceacb4f352298a0b3520178d36391deae576757e919ceec33def445c42fe3"
LR=.003
BETAS=(.9,.98)
DECAY=.002
BATCH=64
TOTAL=768


def folder(root,a,i):
    return root/("v2hesitate"+a+str(i))


def new(i,v):
    setup("cpu",SEED+i)
    return Compass()


def prepare(root,a,i):
    prior,actor,atlas,cfg,trained,old,_=parent.load_actor(root,a,i,parent.VARIANT)
    base=parent.inputs(cfg,trained,parent.VARIANT)
    out=folder(root,a,i)
    out.mkdir(exist_ok=True)
    work,exam,seal=freeze()
    assert seal==LOCK
    model=new(i,"active")
    settings=dict(arm=a,seed=i,source=sig(base),initial=raw_weights(model),count=count(model),
                 seal=seal,steps=TOTAL,lr=LR,betas=list(BETAS),decay=DECAY,batch=BATCH,
                 max_norm=1.,engine=str(torch.__version__),code={k:digest(Path(__file__).with_name(k+".py"))
                    for k in ("hesitate_cell","hesitate_cases","hesitate_tape","hesitate_fit",
                              "relevance_cell","consult_cell","notepad_desk","wholeword_cell")})
    save(out/"settings.json",settings)
    return out,actor,atlas,work,exam,settings,prior,base,old


def optimizer(m):
    return torch.optim.AdamW(m.parameters(),lr=LR,betas=BETAS,weight_decay=DECAY,foreach=False)


def order(i,n,pairs):
    g=torch.Generator().manual_seed(SEED+7*i)
    ids=torch.randint(len(pairs),(TOTAL,16),generator=g)
    chosen=pairs[ids].reshape(TOTAL,32)
    sampled=torch.randint(n,(TOTAL,32),generator=g)
    return torch.cat((chosen,sampled),1)


def verify(p,v,cfg):
    r=read(p/"result.json")
    assert r["configuration"]==sig([cfg,v]) and r["trained"]==digest(p/"parameters.f32")
    assert r["repeated"]==10 and r["steps"]==TOTAL and r["training"]==digest(p/"training.json")
    assert digest(p/"restart100.pt")==r["checkpoint"]
    assert r["lesson"]==digest(p.parent/"practice.json")
    return r


def learn(model,optim,data,k,step):
    inputs,labels=data
    selected=Signal(*(x[k] for x in inputs))
    wanted=labels[k,1]
    normal=wanted>=0
    assert normal[:32].all()
    optim.zero_grad(set_to_none=True)
    new_menu,scope,ready=model(selected)
    assert torch.equal(new_menu[:,::2],selected.menu[:,::2])
    if step==1:
        assert torch.equal(new_menu,selected.menu)
    # First 32 are 16 within-wording pairs, miss first then direct success.
    # The second half teaches when this form of comparison should have scope.
    gate=F.binary_cross_entropy_with_logits(scope,normal.float(),
             weight=torch.where(normal,1.,3.))
    targets=F.binary_cross_entropy_with_logits(ready[normal],wanted[normal].float())
    pair=F.softplus(ready[:32:2]-ready[1:32:2]).mean()
    loss=gate+targets+pair*.5
    assert torch.isfinite(loss)
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    grad={z:float(v.grad.norm()) for z,v in model.named_parameters()} if step in (1,2,100,110,TOTAL) else {}
    optim.step()
    return dict(step=step,objective=float(loss.detach()),size=float(norm),weights=raw_weights(model),
         gate=float(gate.detach()),response=float(targets.detach()),pair=float(pair.detach()),
         asked=int(normal.sum()),scope=int((scope.gt(0)==normal).sum()),
         right=int((ready[normal].gt(0)==wanted[normal].bool()).sum()),
         ordered=int((ready[:32:2]<ready[1:32:2]).sum()),grad=grad)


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
    steps=order(i,len(data[1]),data[2])
    inputs,labels,pairs,mix=data
    if variant=="mixed":
        inputs=inputs._replace(statistics=inputs.statistics[mix])
    assert proof(steps)==read(out/"practice.json")["order"]
    data=inputs,labels
    trail=[]
    path=p/"restart100.pt"
    for j in range(1,111):
        trail.append(learn(model,optim,data,steps[j-1],j))
        if j==100 and not path.exists():
            obj=dict(net=model.state_dict(),optimizer=optim.state_dict(),step=j,recipe=key,
                    rng=torch.get_rng_state())
            atomic(path,lambda f:torch.save(obj,f))
    assert trail[0]['grad']['scope.2.weight']>0 and trail[0]['grad']['ready.0.weight']>0
    assert trail[1]['grad']['scope.0.weight']>0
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
        if j%256==0:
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


def train(root,a,i):
    out,actor,atlas,work,_,cfg,*_=prepare(root,a,i)
    if not (out/"result.json").exists():
        t=time.monotonic()
        data,receipt=build(actor,atlas,work,i)
        save(out/"practice.json",dict(**receipt,order=proof(order(i,len(data[1]),data[2]))))
        print(a,i,cfg["count"],receipt["known"],receipt["need"],receipt["pairs"],
              round(time.monotonic()-t,1),flush=True)
        for v in VARIANTS[::1 if i%2 else -1]:
            study(out,v,cfg,data)
    save(out/"result.json",{v:sig(verify(out/v,v,cfg)) for v in VARIANTS})


def actors(out,actor,cfg):
    res=dict(prior=actor)
    for v in VARIANTS:
        record=verify(out/v,v,cfg)
        assert read(out/"result.json")[v]==sig(record)
        m=new(cfg["seed"],v)
        assign(out/v/"parameters.f32",m)
        assert raw_weights(m)==record["trained"]
        res[v]=attach(actor,m)
    return res


def main(action):
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("arm",choices=parent.MODELS)
    cli.add_argument("seed",type=int,choices=(1,2,3))
    a=cli.parse_args()
    action(a.root,a.arm,a.seed)


if __name__=="__main__":
    main(train)
