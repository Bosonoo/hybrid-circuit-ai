"""WHOLEWORD. Keep the earlier speaker frozen and learn address, permission and output."""
import argparse
from pathlib import Path
import json
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
from torch.nn import functional as F
import numpy as np
from book_train import atomic,assign,count,digest,setup,signature,store,weights
from quarters_train import raw_weights
from wholeword_cell import Region,FEATURE,STEPS,CHANNELS,ROWS,INNER,LOOPS,GAIN
from wholeword_cases import MODELS,SEED,VARIANTS,TRAIN
from wholeword_course import SEAL,GROUP,definitions,lessons,open_body,proof

STEPS_FIT=2048
BATCH=24
LR=.003
DECAY=.002
BETAS=(.9,.98)


def sources():
    return {x:digest(Path(__file__).with_name(x+".py")) for x in (
            "wholeword_cases","wholeword_cell","wholeword_course","wholeword_train",
            "book_cell","book_residual","refrain_cell","typecase_cell","spindle_load",
            "rollcall_cases","ribbon_port","galley_cell","book_train","quarters_train")}


def directory(root,arm,i):
    return root/("v2wholeword"+arm+str(i))


def read(p):
    return json.loads(p.read_bytes())


def order(seed):
    r=np.random.default_rng(SEED+201+seed)
    run=np.stack([r.permutation(TRAIN) for _ in range(16)]).astype("<i8")
    assert np.array_equal(np.sort(run,1),np.tile(np.arange(TRAIN),(16,1)))
    return torch.from_numpy(run.reshape(STEPS_FIT,BATCH))


def build(mode,seed):
    setup("cpu",SEED+seed)
    trainer=Region(mode)
    opt=torch.optim.AdamW(trainer.parameters(),lr=LR,weight_decay=DECAY,betas=BETAS,foreach=False)
    return trainer,opt


def config(arm,i,base,n):
    a,_=build("local",i)
    b,_=build("protect",i)
    assert raw_weights(a)==raw_weights(b)
    return dict(arm=arm,seed=i,body=base,seed_init=SEED+i,origin=raw_weights(a),parameters=count(a),
        parent_state=n,extra_state=ROWS*STEPS*CHANNELS+STEPS*CHANNELS+2,features=FEATURE,loops=LOOPS,
        inner=INNER,rows=ROWS,signs=proof(a.alphabet),width=CHANNELS,cap=STEPS,gain=GAIN,
        structure=SEAL,settings=sources(),engine=str(torch.__version__),batch=BATCH,pack=GROUP,
        updates=STEPS_FIT,order=proof(order(i)),lr=LR,wd=DECAY,betas=list(BETAS),clip=1.,signal=6.)


def teach(actor,data,rows):
    x,y=data.get(rows)
    resp=actor(x)
    g=resp.gate
    use=(y>0)
    recall=use.any(1)
    signs=actor.alphabet[y]
    # Every valid code bit through the first end is a target. The route
    # label is an extra piece of supervision. There is no label for which
    # user word to write or how to read it.
    active=F.softplus(-6.*signs*resp.active).mean(-1)
    penalty=(active*use).sum()/use.sum().clamp_min(1)
    gate=F.binary_cross_entropy_with_logits(g,recall.float())
    joint=penalty+gate
    with torch.no_grad():
        ok=((signs*resp.active>0.).all(-1)|~use).all(1)&recall
        records=dict(spell=float(penalty),switch=float(gate),correct=int(ok.sum()),
                speak=int(((g>=0.)==recall).sum()),requested=int(recall.sum()))
    return joint,records


def update(net,opt,data,rows,j):
    opt.zero_grad(set_to_none=True)
    val,measure=teach(net,data,rows)
    assert torch.isfinite(val)
    val.backward()
    assert all(x.grad is not None for x in net.parameters())
    size=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
    audit={}
    if j in (1,100,110,STEPS_FIT):
        audit={k:float(x.grad.norm()) for k,x in net.named_parameters()}
        if j==1:
            assert all(v>0 for v in audit.values())
    opt.step()
    return dict(step=j,loss=float(val.detach()),norm=float(size),weights=raw_weights(net),**measure,audit=audit)


def restart(path,mode,seed,identity):
    copy=torch.load(path,map_location="cpu",weights_only=True)
    net,opt=build(mode,seed)
    assert copy["meta"]==identity and copy["step"]==100
    net.load_state_dict(copy["net"])
    opt.load_state_dict(copy["opt"])
    torch.set_rng_state(copy["rng"])
    return net,opt


def restore(folder,mode,i,cfg):
    p=folder/mode
    item=read(p/"result.json")
    assert item["settings"]==signature(dict(course=signature(cfg),mode=mode))
    assert item["save"]==digest(p/"save100.pt") and item["through"]==110
    a,_=build(mode,i)
    assert raw_weights(a)==cfg["origin"]
    dest=p/"parameters.f32"
    assert digest(dest)==item["weights"] and item["count"]==STEPS_FIT
    assert item["trace"]==digest(p/"training.json")
    assign(dest,a)
    assert raw_weights(a)==item["weights"]
    return a.eval().requires_grad_(False),item


def train(folder,data,cfg,mode,i):
    p=folder/mode
    p.mkdir(exist_ok=True)
    if (p/"result.json").is_file():
        return restore(folder,mode,i,cfg)[1]
    start=time.monotonic()
    ids=signature(dict(course=signature(cfg),mode=mode))
    schedule=order(i)
    assert proof(schedule)==cfg["order"]
    net,opt=build(mode,i)
    assert raw_weights(net)==cfg["origin"]
    checkpoint=p/"save100.pt"
    rows=[]
    for j in range(1,111):
        r=update(net,opt,data,schedule[j-1],j)
        rows.append(r)
        if j==100 and not checkpoint.exists():
            save=dict(meta=ids,step=j,net=net.state_dict(),opt=opt.state_dict(),rng=torch.get_rng_state())
            atomic(checkpoint,lambda f:torch.save(save,f))
    body,learn=restart(checkpoint,mode,i,ids)
    assert raw_weights(body)==rows[99]["weights"]
    for j in range(101,111):
        assert update(body,learn,data,schedule[j-1],j)==rows[j-1]
    assert raw_weights(body)==raw_weights(net)
    print(mode,i,"replayed",round(time.monotonic()-start,3),flush=True)
    for j in range(111,STEPS_FIT+1):
        r=update(body,learn,data,schedule[j-1],j)
        rows.append(r)
        if j%512==0:
            print(mode,i,j,round(r["loss"],5),r["correct"],r["requested"],round(time.monotonic()-start,2),
                  flush=True)
    trace=p/"training.json"
    if not trace.exists():
        store(trace,rows)
    assert read(trace)==rows
    final=p/"parameters.f32"
    if not final.exists():
        weights(final,body)
    assert digest(final)==raw_weights(body)==rows[-1]["weights"]
    store(p/"result.json",dict(settings=ids,weights=digest(final),trace=digest(trace),
          original=rows[99]["weights"],save=digest(checkpoint),ten=signature(rows[100:110]),
          through=110,count=len(rows),seconds=time.monotonic()-start))
    return restore(folder,mode,i,cfg)[1]


def run(root,arm,i):
    folder=directory(root,arm,i)
    folder.mkdir(exist_ok=True)
    reader,port,support=open_body(root,arm,i)
    old=sum(t.numel() for fields in reader.net.initial(1) for t in fields)
    cfg=config(arm,i,support,old)
    settings=folder/"settings.json"
    if not settings.exists():
        store(settings,cfg)
    assert read(settings)==cfg
    if all((folder/m/"result.json").is_file() for m in VARIANTS):
        for mode in VARIANTS:
            restore(folder,mode,i,cfg)
        return
    _,course,lock=definitions(root)
    start=time.monotonic()
    data,sense=lessons(reader,port,course)
    spent=time.monotonic()-start
    assert raw_weights(reader.net)==support["sha256"]
    print(arm,i,"practice",sense["words"],sense["body_contacts"],"sensory seconds",round(spent,3),flush=True)
    audit=folder/"practice.json"
    if not audit.exists():
        store(audit,dict(setup=signature(cfg),sense=sense,seconds=spent,lock=lock))
    assert read(audit)["sense"]==sense
    for mode in VARIANTS[::1 if i%2 else -1]:
        train(folder,data,cfg,mode,i)
    assert proof(data.values)==sense["tape"]


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("body",choices=MODELS)
    p.add_argument("seed",type=int,choices=(1,2,3))
    v=p.parse_args()
    run(v.root,v.body,v.seed)
