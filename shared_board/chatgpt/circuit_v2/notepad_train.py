"""NOTEPAD. Paired local fitting with identical inputs up to the visible file."""
from pathlib import Path
import sys
import time
import argparse
import torch
import numpy as np
from torch.nn import functional as F

sys.path.insert(0,str(Path(__file__).resolve().parent))
from notepad_course import (ARMS,SEED,SEAL,MODELS,LESSONS,PACK,verified,directory,assemble_model,pair,
                            read,digest,proof,raw_weights,sig,setup)
from notepad_cell import (DeskRegion,STATE_SIZE,STEPS,CHANNELS,ROWS,THRESHOLD)
from book_train import atomic,assign,store,weights,count
from bookplate_train import source as prior

BATCH=24
PASSES=24
UPDATES=PASSES*LESSONS//BATCH
LR=.003
WD=.002
BETAS=(.9,.98)
CODES=6.


def required():
    earlier=prior()
    return dict(earlier,**{k:digest(Path(__file__).with_name(k+".py")) for k in
          ("notepad_cases","notepad_cell","notepad_course","notepad_train","wholeword_cases",
           "wholeword_cell","wholeword_course","wholeword_train","spindle_load","typecase_cell",
           "ribbon_port","daybook_cell","quarters_train","book_train") if k not in earlier})


def schedule(i):
    r=np.random.default_rng(SEED+503+i)
    sets=np.stack([r.permutation(LESSONS) for _ in range(PASSES)]).astype("<i8")
    assert np.array_equal(np.sort(sets,1),np.tile(np.arange(LESSONS),(PASSES,1)))
    return torch.from_numpy(sets.reshape(UPDATES,BATCH))


def create(i):
    setup("cpu",SEED+i)
    module=DeskRegion()
    opt=torch.optim.AdamW(module.parameters(),lr=LR,betas=BETAS,weight_decay=WD,foreach=False)
    return module,opt


def config(model,arm,i,identity):
    return dict(arm=arm,seed=i,body=identity,seal=SEAL,start=SEED+i,initial=raw_weights(model),
            parameters=count(model),added_state=STATE_SIZE,code=required(),rate=LR,decay=WD,
            betas=list(BETAS),updates=UPDATES,batch=BATCH,passes=PASSES,course=LESSONS,
            order=proof(schedule(i)),norm=1.,signal=CODES,threshold=THRESHOLD,pack=PACK,
            engine=str(torch.__version__),rows=ROWS,steps=STEPS,channels=CHANNELS)


def loss(net,data,ids):
    pulse,tag,visible,action,example=data.take(ids)
    x=net(pulse,tag,visible)
    routing=F.cross_entropy(x.action[visible],action[visible])
    accurate=(action==0)|(action==1)
    bits=example>0
    word=bits.any(-1)
    switch=F.binary_cross_entropy_with_logits(x.speak[accurate],word.float()[accurate]) if (
                accurate.any()) else x.speak.sum()*0
    matches=x.spelling*net.alphabet[example]
    penalty=(F.softplus(-CODES*matches).mean(-1)*bits).sum()/bits.sum().clamp_min(1)
    with torch.no_grad():
        high,index=x.action.softmax(-1).max(-1)
        right=(index==action)&(high>=THRESHOLD)&visible
        hit=(((matches>0).all(-1)|~bits).all(-1)&(x.speak>=0))&word
        stats=dict(route=float(routing),gate=float(switch),spell=float(penalty),
                   observed=int(visible.sum()),chosen=int(right.sum()),targets=int(word.sum()),
                   original=int((accurate&~word).sum()),words=int(hit.sum()),
                   silent=int((visible&(action==2)).sum()),bad=int(((action==2)&(high>=THRESHOLD)&(index!=2)).sum()))
    return routing+switch+penalty,stats


def learn(net,optimizer,data,ids,t):
    optimizer.zero_grad(set_to_none=True)
    cost,observed=loss(net,data,ids)
    assert torch.isfinite(cost)
    cost.backward()
    norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
    audit={}
    if t in (1,100,110,UPDATES):
        audit={k:float(p.grad.norm()) for k,p in net.named_parameters()}
        assert all(np.isfinite(v) for v in audit.values())
    optimizer.step()
    return dict(step=t,objective=float(cost.detach()),size=float(norm),**observed,
                weights=raw_weights(net),gradients=audit)


def proof_case(folder,course,cfg):
    root=folder/course
    rec=read(root/"result.json")
    assert rec["settings"]==sig(dict(lesson=course,cfg=sig(cfg)))
    assert rec["parameters"]==digest(root/"parameters.f32")
    assert rec["training"]==digest(root/"training.json")
    assert rec["save"]==digest(root/"restart100.pt")
    assert rec["count"]==UPDATES and rec["verified"]==110
    return rec


def use(root,arm,i,lesson):
    folder=directory(root,arm,i)
    actor,bank,base=assemble_model(root,arm,i)
    net=actor.net.region
    cfg=read(folder/"settings.json")
    assert config(net,arm,i,base)==cfg
    receipt=proof_case(folder,lesson,cfg)
    assign(folder/lesson/"parameters.f32",net)
    assert raw_weights(net)==receipt["parameters"]
    actor.net.eval().requires_grad_(False)
    return actor,bank,cfg,receipt


def save(path,payload):
    if not path.is_file():
        store(path,payload)
    assert read(path)==payload


def fit(folder,course,data,cfg,i):
    p=folder/course
    p.mkdir(exist_ok=True)
    if (p/"result.json").exists():
        return proof_case(folder,course,cfg)
    plan=schedule(i)
    t=time.monotonic()
    net,opt=create(i)
    key=sig(dict(lesson=course,cfg=sig(cfg)))
    assert raw_weights(net)==cfg["initial"]
    check=p/"restart100.pt"
    trail=[]
    for j in range(1,111):
        trail.append(learn(net,opt,data,plan[j-1],j))
        if j==100 and not check.exists():
            payload=dict(net=net.state_dict(),opt=opt.state_dict(),state=torch.get_rng_state(),
                         params=key,iteration=j)
            atomic(check,lambda f:torch.save(payload,f))
    copia,opt2=create(i)
    v=torch.load(check,map_location="cpu",weights_only=True)
    assert (v["params"],v["iteration"])==(key,100)
    copia.load_state_dict(v["net"])
    assert raw_weights(copia)==trail[99]["weights"]
    opt2.load_state_dict(v["opt"])
    torch.set_rng_state(v["state"])
    for j in range(101,111):
        assert learn(copia,opt2,data,plan[j-1],j)==trail[j-1]
    assert raw_weights(copia)==raw_weights(net)
    print(course,i,"resumed",round(time.monotonic()-t,2),flush=True)
    for j in range(111,UPDATES+1):
        trail.append(learn(copia,opt2,data,plan[j-1],j))
        if j%384==0:
            print(course,i,j,round(trail[-1]["objective"],4),round(time.monotonic()-t,2),flush=True)
    save(p/"training.json",trail)
    dest=p/"parameters.f32"
    if not dest.exists():
        weights(dest,copia)
    assert digest(dest)==raw_weights(copia)==trail[-1]["weights"]
    store(p/"result.json",dict(settings=key,count=UPDATES,save=digest(check),
           training=digest(p/"training.json"),ten=sig(trail[100:110]),verified=110,
           parameters=digest(dest),seconds=time.monotonic()-t))
    return proof_case(folder,course,cfg)


def run(root,arm,i):
    tests,courses,seal=verified()
    actor,atlas,origin=assemble_model(root,arm,i)
    folder=directory(root,arm,i)
    folder.mkdir(exist_ok=True)
    cfg=config(actor.net.region,arm,i,origin)
    save(folder/"settings.json",cfg)
    if all((folder/z/"result.json").is_file() for z in ARMS):
        for a in ARMS:
            proof_case(folder,a,cfg)
        return
    start=time.monotonic()
    data,measured=pair(actor,atlas,courses)
    p=folder/"course.json"
    if not p.exists():
        store(p,dict(config=sig(cfg),material=seal,measured=measured,seconds=time.monotonic()-start))
    assert read(p)["measured"]==measured and read(p)["config"]==sig(cfg)
    assert raw_weights(actor.net.body)==origin["parent"]["sha256"]
    print(arm,i,"paired",round(time.monotonic()-start,2),flush=True)
    for a in ARMS[::1 if i%2 else -1]:
        fit(folder,a,data[a],cfg,i)
        assert proof(data[a].flat)==measured[a]["lights"]


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("arm",choices=MODELS)
    parser.add_argument("seed",type=int,choices=(1,2,3))
    args=parser.parse_args()
    run(args.root,args.arm,args.seed)
