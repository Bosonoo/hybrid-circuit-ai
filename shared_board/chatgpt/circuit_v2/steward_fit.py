"""STEWARD. Rehearse old examples while learning when to overwrite each row."""
from pathlib import Path
import argparse
import sys
import time
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from steward_cases import create,RNG,MODES,MODELS,TESTS,ARCHIVE,VIEWS
from steward_cell import Permission,WIDTH,BOUND,Region
from wholeword_train import (atomic,assign,count,digest,setup,signature,store,weights,raw_weights,
    directory,restore,read,lessons,config,teach,proof,open_body,DECAY,BETAS)

SEAL="648288fa9d14949f9b3999fb53346f223492a324dd3339f01f1541042d136baf"
UPDATES=1024
BATCH=24
RATE=.001
EPOCHS=8


def folder(root,arm,i):
    return root/("v2steward"+arm+str(i))


def parent(root,arm,i):
    base=directory(root,arm,i)
    reader,port,source=open_body(root,arm,i)
    scalar=sum(v.numel() for level in reader.net.initial(1) for v in level)
    cfg=read(base/"settings.json")
    assert cfg==config(arm,i,source,scalar)
    frozen,receipt=restore(base,"local",i,cfg)
    assert receipt["weights"]==raw_weights(frozen)
    return reader,port,frozen,cfg


def order(i):
    r=np.random.default_rng(RNG+1200+i)
    panel=np.stack([r.permutation(3072) for _ in range(EPOCHS)]).astype("<i8")
    assert np.array_equal(np.sort(panel,axis=1),np.tile(np.arange(3072),(EPOCHS,1)))
    return torch.from_numpy(panel.reshape(UPDATES,BATCH))


def new(mode,seed):
    setup("cpu",RNG+seed)
    return Region("local") if mode=="plain" else Permission(mode)


def model(old,mode,i):
    actor=new(mode,i)
    missing,extra=actor.load_state_dict(old.state_dict(),strict=False)
    assert not extra and bool(missing)==(mode!="plain")
    assert all(torch.equal(v,actor.state_dict()[k]) for k,v in old.state_dict().items())
    opt=torch.optim.AdamW(actor.parameters(),lr=RATE,weight_decay=DECAY,betas=BETAS,foreach=False)
    return actor,opt


def settings(arm,i,cfg,base):
    direct,blind,row=[new(mode,i) for mode in MODES]
    assert raw_weights(blind)==raw_weights(row) and count(blind)==count(row)
    return dict(parent=signature(cfg),origin=base["weights"],arm=arm,seed=i,course=SEAL,
         source=cfg["body"]["sha256"],plain=count(direct),extended=count(row),width=WIDTH,
         bound=BOUND,engine=str(torch.__version__),batch=BATCH,updates=UPDATES,beta1=BETAS[0],
         beta2=BETAS[1],learning=RATE,decay=DECAY,clip=1.,epochs=EPOCHS,order=proof(order(i)),
         state=cfg["extra_state"],body_state=cfg["parent_state"],code={
            name:digest(Path(__file__).with_name(name+".py")) for name in ("steward_cases",
            "steward_cell","steward_fit","wholeword_train","wholeword_course","wholeword_cell",
            "wholeword_cases","dilution_cell")})


def save(p,d):
    if not p.exists():
        store(p,d)
    assert read(p)==d


def deploy(where,mode,cfg):
    origin="row" if mode=="rotate" else mode
    p=where/origin
    rec=read(p/"result.json")
    assert rec["config"]==signature(cfg) and rec["mode"]==origin
    assert rec["weights"]==digest(p/"finish.f32") and rec["steps"]==UPDATES
    assert rec["trace"]==digest(p/"training.json") and rec["checkpoint"]==digest(p/"at100.pt")
    actor=new(mode,cfg["seed"])
    assign(p/"finish.f32",actor)
    assert raw_weights(actor)==rec["weights"]
    return actor.eval().requires_grad_(False),rec["weights"]


def update(actor,opt,data,idx,j):
    opt.zero_grad(set_to_none=True)
    loss,score=teach(actor,data,idx)
    loss.backward()
    assert torch.isfinite(loss) and all(p.grad is not None for p in actor.parameters())
    norm=torch.nn.utils.clip_grad_norm_(actor.parameters(),1.,error_if_nonfinite=True)
    audit={}
    if j in (1,2,100,110,UPDATES):
        audit={k:float(x.grad.norm()) for k,x in actor.named_parameters()}
        if isinstance(actor,Permission) and j in (1,2):
            assert audit["influence.weight"]>0
            for k in ("compare.weight","offer.weight","keys","signal.weight"):
                assert (audit[k]==0)==(j==1)
    opt.step()
    return dict(step=j,norm=float(norm),loss=float(loss.detach()),weights=raw_weights(actor),
             **score,audit=audit)


def fit(where,data,mode,old,cfg):
    i=cfg["seed"]
    p=where/mode
    p.mkdir(exist_ok=True)
    if (p/"result.json").is_file():
        deploy(where,mode,cfg)
        return
    start=time.monotonic()
    idx=order(i)
    net,opt=model(old,mode,i)
    first=raw_weights(net)
    assert proof(idx)==cfg["order"]
    zero=0.
    with torch.no_grad():
        for k in range(4):
            pulse,_=data.get(idx[k])
            for a,b in zip(old(pulse),net(pulse),strict=True):
                zero=max(zero,float((a-b).abs().max()))
        assert zero==0.
    log=[]
    file=p/"at100.pt"
    for j in range(1,111):
        log.append(update(net,opt,data,idx[j-1],j))
        if j==100 and not file.exists():
            local=dict(mode=mode,step=j,cfg=signature(cfg),net=net.state_dict(),
                       opt=opt.state_dict(),rng=torch.get_rng_state())
            atomic(file,lambda f:torch.save(local,f))
    again,learn=model(old,mode,i)
    snap=torch.load(file,map_location="cpu",weights_only=True)
    assert snap["cfg"]==signature(cfg) and snap["mode"]==mode and snap["step"]==100
    again.load_state_dict(snap["net"])
    learn.load_state_dict(snap["opt"])
    torch.set_rng_state(snap["rng"])
    assert raw_weights(again)==log[99]["weights"]
    for j in range(101,111):
        assert update(again,learn,data,idx[j-1],j)==log[j-1]
    assert raw_weights(again)==raw_weights(net)
    for j in range(111,UPDATES+1):
        rec=update(again,learn,data,idx[j-1],j)
        log.append(rec)
        if j%512==0:
            print(cfg["arm"],i,mode,j,round(rec["loss"],4),round(time.monotonic()-start,1),flush=True)
    save(p/"training.json",log)
    output=p/"finish.f32"
    if not output.exists():
        weights(output,again)
    assert log[-1]["weights"]==digest(output)
    save(p/"result.json",dict(config=signature(cfg),mode=mode,weights=digest(output),
        trace=digest(p/"training.json"),checkpoint=digest(file),zero=zero,initial=first,
        steps=UPDATES,ten=signature(log[100:110]),seconds=time.monotonic()-start))
    deploy(where,mode,cfg)


def run(root,arm,seed):
    old=directory(root,arm,seed)
    job=folder(root,arm,seed)
    course,panels,lock=create(root)
    assert signature(lock)==SEAL
    reader,port,model0,base=parent(root,arm,seed)
    cfg=settings(arm,seed,base,read(old/"local"/"result.json"))
    assert cfg["origin"]==raw_weights(model0)
    job.mkdir(exist_ok=True)
    save(job/"settings.json",cfg)
    if (job/"trained.json").exists():
        for m in MODES:
            deploy(job,m,cfg)
        return
    begin=time.monotonic()
    data,receipt=lessons(reader,port,course)
    elapsed=time.monotonic()-begin
    item=job/"lesson.json"
    if not item.exists():
        store(item,dict(cfg=signature(cfg),receipt=receipt,course=lock,elapsed=elapsed))
    assert read(item)["receipt"]==receipt
    assert raw_weights(reader.net)==cfg["source"]
    print(arm,seed,"course",receipt["words"],round(elapsed,1),flush=True)
    for mode in MODES[seed-1:]+MODES[:seed-1]:
        fit(job,data,mode,model0,cfg)
    assert proof(data.values)==receipt["tape"] and cfg["origin"]==raw_weights(model0)
    save(job/"trained.json",dict(config=signature(cfg),lesson=digest(item),
         runs={mode:digest(job/mode/"result.json") for mode in MODES}))


if __name__=="__main__":
    cmd=argparse.ArgumentParser()
    cmd.add_argument("root",type=Path)
    cmd.add_argument("arm",choices=MODELS)
    cmd.add_argument("seed",type=int,choices=(1,2,3))
    a=cmd.parse_args()
    run(a.root,a.arm,a.seed)
