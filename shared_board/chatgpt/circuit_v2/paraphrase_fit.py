"""PARAPHRASE. Reuse the existing query path. No teacher remains at evaluation."""
from pathlib import Path
from typing import NamedTuple
import argparse
import copy
import json
import sys
import time
import torch
from torch.nn import functional as F

sys.path.insert(0,str(Path(__file__).resolve().parent))
from book_train import signature,digest,store,atomic
from dovetail_train import (restore,directory as prior,setup,runner,stimuli,targets,vector,
                  digest_array,BODIES,KEYS,WIDTH,THRESHOLD,SETTLE,VAL,N,A,GAIN)
from dovetail_cell import readout,finished
from paraphrase_cases import freeze,stamp,SALT

SEAL="e3d32d3906b79e4b32f0fd143918604c14d72a027acb5510f12539f236a2e12f"
MODES=("answer","paired","shuffled")
NACC=384
GROUP=4
UPDATES=1152
EPOCHS=12
RATE=.003
DECAY=.002
BETAS=(.9,.999)
FACTOR=.25
MARGIN=.35


def read(p):
    return json.loads(p.read_bytes())


def save(p,x):
    if not p.exists():
        store(p,x)
    assert read(p)==x


def folder(root,f,i):
    return root/("v2paraphrase"+f+str(i))


def order(seed):
    g=torch.Generator().manual_seed(SALT+997*seed)
    return torch.stack([torch.randperm(NACC,generator=g) for _ in range(EPOCHS)]).view(UPDATES,GROUP)


def configuration(f,seed,meta,origin):
    return dict(family=f,seed=seed,seal=SEAL,body=signature(meta),origin=origin["weights"],
             taught=(2*WIDTH+1)*KEYS,arms=list(MODES),episodes=NACC,views=6,batch=GROUP,
             lr=RATE,decay=DECAY,betas=list(BETAS),term=FACTOR,limit=MARGIN,clip=1.,threshold=THRESHOLD,
             passes=EPOCHS,updates=UPDATES,schedule=digest_array(order(seed)),
             version=str(torch.__version__),code={name:digest(Path(__file__).with_name(name+".py"))
             for name in ("paraphrase_cases","paraphrase_fit","dovetail_cell","dovetail_sense",
                          "dovetail_cases","dovetail_train")})


def open_body(root,f,i):
    p=prior(root,f,i)
    reader,bank,identity=runner(root,f,i)
    meta=read(p/"settings.json")
    n=sum(t.numel() for field in reader.net.initial(1) for t in field)
    assert meta==setup(f,i,identity,n)
    model,fit=restore(p,"both",i,signature(meta))
    return reader,bank,model,configuration(f,i,meta,fit)


class Tape(NamedTuple):
    field:torch.Tensor
    bank:torch.Tensor
    targets:torch.Tensor
    source:torch.Tensor
    eligible:torch.Tensor


@torch.no_grad()
def collect(actor,x,rows):
    assert x.shape[:2]==(6*NACC,2)
    # Six differently worded or directed requests branch from one actual
    # account. There is no update shared across unrelated histories.
    original=x[::6,0]
    drift=float((x[:,0]-original.repeat_interleave(6,0)).abs().max())
    assert drift<.0005
    _,_,common=actor(original,actor.initial(NACC))
    caught=[]
    handle=actor.ask.register_forward_pre_hook(lambda m,z:caught.append(z[0]))
    try:
        term=actor.activity(x[:,1])
    finally:
        handle.remove()
    assert len(caught)==1
    fields=caught[0]
    stored=term.carry[:,:,None]*common.repeat_interleave(6,0)+term.update
    teacher=term.query
    assert torch.equal(actor.ask(fields).softmax(-1),teacher)
    voltage=readout(stored,teacher)
    # The following part belongs to the trainer. No correct answers or
    # eligibility flags were available to the computations above.
    tasks,y=targets(rows)
    assert tasks.min()>=3 and torch.equal(y.view(NACC,6,N)[:,:3],y.view(NACC,6,N)[:,3:])
    result,end=finished(voltage.argmax(-1))
    right=((result==y).all(1)&end).reshape(NACC,6)
    eligible=right[:,:3].all(1)
    source=teacher.view(NACC,6,KEYS)[:,:3].contiguous()
    data=Tape(fields.view(NACC,6,-1),stored.view(NACC,6,KEYS,VAL),y.view(NACC,6,N),source,eligible)
    diff=(stored.view(NACC,6,KEYS,VAL)[:,:3]-stored.view(NACC,6,KEYS,VAL)[:,3:]).abs()
    # For the frozen read comparison apply both distributions to exactly
    # the same alternative bank after that specific question has written.
    common_read=readout(stored.view(NACC,6,KEYS,VAL)[:,3:].reshape(-1,KEYS,VAL),
                        source.reshape(-1,KEYS))
    token,stop=finished(common_read.argmax(-1))
    hit=stop&(token==data.targets[:,3:].reshape(-1,N)).all(1)
    proof=dict(clean=int(right[:,:3].sum()),changed=int(right[:,3:].sum()),given=int(hit.sum()),
           eligible=int(eligible.sum()),total=NACC,pairs=3*NACC,shared=drift,mean_delta=float(diff.mean()),
           learnable=int((hit.reshape(-1,3)&eligible[:,None]).sum()),
           **{"sha_"+k:digest_array(z) for k,z in zip(Tape._fields,data)})
    return data,proof


def objective(student,data,mode,idx):
    field,bank,y,teacher,eligible=(u[idx] for u in data)
    n=len(idx)
    q=student(field.reshape(n*6,-1)).log_softmax(-1)
    read=readout(bank.reshape(-1,KEYS,VAL),q.exp())
    basic=F.cross_entropy(read.flatten(0,1),y.flatten())
    # Sum probabilities over the same 32 rows the reader uses. Positive
    # and negative teachers differ only in the addressed role here.
    shift=1 if mode=="shuffled" else 0
    t=teacher.roll(shift,1)
    logq=q.view(n,6,KEYS)[:,3:]
    ll=torch.bmm(logq,t.transpose(-1,-2))
    yes=ll.diagonal(dim1=1,dim2=2)
    no=ll.masked_fill(torch.eye(3,dtype=torch.bool)[None],-torch.inf).amax(2)
    dist=F.kl_div(logq,t,reduction="none").sum(-1)
    contrast=(MARGIN+no-yes).relu()
    def valid(values):
        return (values.mean(1)*eligible).sum()/eligible.sum().clamp_min(1)
    pair=valid(dist)
    gap=valid(contrast)
    loss=basic+(0. if mode=="answer" else FACTOR)*(pair+gap)
    with torch.no_grad():
        word,end=finished(read.argmax(-1))
        ok=(end&(word==y.reshape(-1,N)).all(1)).reshape(n,6)
        measures=dict(spelling=float(basic),alignment=float(pair),separation=float(gap),
          allowed=int(eligible.sum()),first=int(ok[:,:3].sum()),second=int(ok[:,3:].sum()),
          strongest=int(((yes>no)&eligible[:,None]).sum()))
    return loss,measures


def build(actor):
    proj=copy.deepcopy(actor.ask).requires_grad_(True)
    assert sum(p.numel() for p in proj.parameters())==(2*WIDTH+1)*KEYS
    opt=torch.optim.AdamW(proj.parameters(),lr=RATE,weight_decay=DECAY,betas=BETAS,foreach=False)
    return proj,opt


def step(model,opt,data,idx,kind,number):
    opt.zero_grad(set_to_none=True)
    loss,msg=objective(model,data,kind,idx)
    assert torch.isfinite(loss)
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    if number==1:
        assert model.weight.grad.abs().sum()>0 and model.bias.grad.abs().sum()>0
    opt.step()
    return dict(step=number,total=float(loss.detach()),norm=float(norm),
                     weights=digest_array(vector(model)),**msg)


def deploy(actor,p,mode,cfg):
    here=p/mode
    rec=read(here/"result.json")
    assert rec["identity"]==signature(dict(train=signature(cfg),mode=mode))
    assert rec["file"]==digest(here/"read.pt") and rec["trace"]==digest(here/"training.json")
    doc=torch.load(here/"read.pt",weights_only=True,map_location="cpu")
    assert doc["identity"]==rec["identity"] and doc["step"]==UPDATES
    prod=copy.deepcopy(actor)
    prod.ask.load_state_dict(doc["ask"])
    assert digest_array(vector(prod.ask))==rec["query"]
    assert digest_array(vector(prod))==rec["weights"]
    assert not any(v.requires_grad for v in prod.parameters())
    return prod,rec


def run_arm(actor,tape,root,cfg,mode):
    p=root/mode
    p.mkdir(exist_ok=True)
    if (p/"result.json").is_file():
        return deploy(actor,root,mode,cfg)[1]
    start=time.monotonic()
    key=signature(dict(train=signature(cfg),mode=mode))
    steps=order(cfg["seed"])
    assert digest_array(steps)==cfg["schedule"]
    model,opt=build(actor)
    stats=[]
    filename=p/"restart.pt"
    for j in range(110):
        stats.append(step(model,opt,tape,steps[j],mode,j+1))
        if j==99 and not filename.exists():
            snapshot=dict(ask=model.state_dict(),optim=opt.state_dict(),
                          rng=torch.get_rng_state(),identity=key,step=100)
            atomic(filename,lambda f:torch.save(snapshot,f))
    saved=torch.load(filename,map_location="cpu",weights_only=True)
    assert saved["identity"]==key and saved["step"]==100
    model,opt=build(actor)
    model.load_state_dict(saved["ask"])
    opt.load_state_dict(saved["optim"])
    torch.set_rng_state(saved["rng"])
    assert digest_array(vector(model))==stats[99]["weights"]
    for j in range(100,110):
        assert step(model,opt,tape,steps[j],mode,j+1)==stats[j]
    for j in range(110,UPDATES):
        stats.append(step(model,opt,tape,steps[j],mode,j+1))
    assert sum(x["allowed"] for x in stats)==EPOCHS*int(tape.eligible.sum())
    save(p/"training.json",stats)
    last=p/"read.pt"
    if not last.exists():
        atomic(last,lambda f:torch.save(dict(ask=model.state_dict(),step=UPDATES,identity=key),f))
    body=copy.deepcopy(actor)
    body.ask.load_state_dict(model.state_dict())
    assert digest_array(vector(actor))==cfg["origin"]
    save(p/"result.json",dict(identity=key,trace=digest(p/"training.json"),file=digest(last),
            query=digest_array(vector(model)),weights=digest_array(vector(body)),count=UPDATES,
            restart=digest(filename),step100=stats[99]["weights"],ten=signature(stats[100:110]),
            seconds=time.monotonic()-start))
    return deploy(actor,root,mode,cfg)[1]


def practice(actor,bank,contacts,rows):
    # The two calls use identical geometry for the six parallel questions
    # per account and pair, regardless of the changed visible words.
    halves=[]
    proofs=[]
    for branch in range(2):
        sub=[v for j,v in enumerate(rows) if (j%6)//3==branch]
        x,exposure=stimuli(actor,bank,"course",sub)
        halves.append(x.view(NACC,3,*x.shape[1:]))
        proofs.append(exposure)
    data=torch.cat(halves,1).flatten(0,1)
    tape,receipt=collect(contacts,data,rows)
    return tape,dict(exposures=proofs,**receipt)


def train(root,f,i):
    place=folder(root,f,i)
    place.mkdir(exist_ok=True)
    actor,bank,contacts,cfg=open_body(root,f,i)
    rows,_,seal=freeze()
    assert stamp(seal)==SEAL
    save(place/"settings.json",cfg)
    if all((place/m/"result.json").is_file() for m in MODES):
        for m in MODES:
            deploy(contacts,place,m,cfg)
        return
    begin=time.monotonic()
    tape,snapshot=practice(actor,bank,contacts,rows)
    info=place/"course.json"
    if not info.exists():
        store(info,dict(seal=seal,settings=signature(cfg),seconds=time.monotonic()-begin,**snapshot))
    prev=read(info)
    assert prev["seal"]==seal and prev["settings"]==signature(cfg)
    assert all(prev[k]==v for k,v in snapshot.items())
    print(f,i,"eligible",prev["eligible"],"of",NACC,round(prev["seconds"],2),flush=True)
    for k in MODES[i-1:]+MODES[:i-1]:
        rec=run_arm(contacts,tape,place,cfg,k)
        print(f,i,k,rec["count"],round(rec["seconds"],2),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("body",choices=BODIES)
    parser.add_argument("seed",type=int,choices=(1,2,3))
    a=parser.parse_args()
    train(a.root,a.body,a.seed)
