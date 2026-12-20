"""TAPESTRY. Same WEFT currents. Extra supervision is training-only."""
import itertools
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import sys
import time
import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0,str(Path(__file__).resolve().parent))
from book_train import setup,arc,atomic,store,assign,signature,digest,weights,trace_tensor,count
from galley_local import Pace
from quarters_train import raw_weights,SAVE
from quarters_cases import STEPS,BATCH,exam
from spindle_load import prepared
from weftr_cases import B,TURN,N,LENGTH,REGULAR
from weft_cell import (Weft,Binder,patches,alphabet_taps,sensory,last_voltage,integrate,norm,
   TYPES,H,WORDS,P,C,WIDTH,SEED,LIMIT,POWER)

FAMILIES=("balladlarge","briefbase","equalres")
RATE=.002
TEACH=.50



from weftr_train import assemble as classic
from weft_train import check,lesson as lights
from tapestry_cases import seal


def source():
    from weftr_train import source as earlier
    return dict(earlier(),**{k:digest(Path(__file__).with_name(k+".py")) for k in
                ("tapestry_train","tapestry_cases")})


def references(root,seed):
    d=root/("v2tapestrydata"+str(seed))
    obj=json.loads((d/"settings.json").read_bytes())
    assert obj["engine"]==digest(Path(__file__).with_name("tapestry_cases.py"))
    assert obj["study"]==seal() and obj["seed"]==seed
    cols={}
    for k,s in obj["hashes"].items():
        file=d/(k+".npy")
        assert digest(file)==s
        cols[k]=torch.from_numpy(np.load(file,allow_pickle=False)).long().unflatten(0,(STEPS,B))
    y=cols["positions"]
    key=cols["query"]
    assert y.shape==(STEPS,B,TURN,WORDS) and key.shape==(STEPS,B)
    assert ((0<=key[:,:BATCH])&(key[:,:BATCH]<3)).all() and (key[:,BATCH:]==-1).all()
    assert not (y[:,BATCH:]!=N).any()
    return obj,cols


def assemble(root,seed,family,device):
    parent,nets,opts,config,data=classic(root,seed,family,device)
    obj,cols=references(root,seed)
    assert obj["parent"]==config["course"]
    data.update(cols)
    assert int(data["pairs"].sum())==obj["active"]
    cfg=dict(config,code=source(),assignment=signature(obj),fresh=seal(),alignments=24)
    return parent,nets,opts,cfg,data


def lesson(base,data,i,device):
    x=lights(base,data,i,device)
    return (*x,data["positions"][i,:BATCH].to(device),data["query"][i,:BATCH].to(device))


def write_sequence(binder,feature,batch):
    board,end,data=feature
    steps=len(board)//batch
    v,k,r=binder.proposal(board,end,data)
    hidden=v.new_zeros(batch,WORDS,P*C)
    vals=[z.unflatten(0,(batch,steps)).unbind(1) for z in (v,k,data[-1])]
    for vote,keep,patterns in zip(*vals,strict=True):
        hidden=integrate(hidden,vote,keep,patterns)
    contact=torch.cat((v,k),-1).unflatten(0,(batch,steps))
    return contact,hidden,r.reshape(batch,steps,-1)[:,-1]


PLACEMENTS=tuple(itertools.permutations(range(WORDS)))


def events(contact,read,positions,key):
    """Each event is a consistent matching of four identities to four rows.

    Positions are ordered by role. The unused fourth target is hold. The
    first three required words differ so the 24 complete events are disjoint.
    Each returned column is the log probability of one complete history.
    """
    batch,steps,rows,a=contact.shape
    assert a==N+1 and rows==WORDS and read.shape==(batch,WORDS+1)
    ids=torch.arange(a,device=contact.device)
    values=(positions[:,:,:,None]==ids).float()
    logp=contact.clamp_min(1.e-30).log()
    # For each role and actual row compute the total cost of all four writes.
    event=torch.matmul(values,logp.transpose(-1,-2)).sum(1)
    roles=torch.arange(rows,device=contact.device)
    requested=roles[None,:]==key[:,None]
    query=read[:,:rows].clamp_min(1.e-30).log()
    event=event+requested.float()[:,:,None]*query[:,None,:]
    assign=torch.tensor(PLACEMENTS,device=contact.device)
    pattern=(assign[:,:,None]==roles).float()
    return event.flatten(1)@pattern.flatten(1).T


def either(ll,advised):
    denom=WORDS*TURN+1
    both=torch.stack((-torch.logsumexp(ll,1),-ll[:,0]),dim=1)
    return both[:,int(advised)].mean()/denom


def objective(binder,inputs):
    feat,marks,targets,code,positions,key=inputs
    w,bank,read=write_sequence(binder,feat,len(targets))
    selected=torch.bmm(read[:,None,:WORDS],bank).reshape(-1,P,C)
    truth=code[targets]
    known=(targets!=0).float()
    expected=(truth*selected).mean(-1)
    # Cost on each answer spelling including stop. Exact word code is the
    # unique maximum. No external operation or field target on these contacts.
    error=(1.-expected)+.25*(truth-selected).square().mean(-1)
    emit=((known*error).sum(1)/known.sum(1).clamp_min(1.))[:BATCH].mean()
    # Rehearsal and first-answer activation supervise the extra outlet.
    idle=read[:,WORDS].clamp(1.e-6,1.-1.e-6)
    ready=-torch.log1p(-idle[:BATCH]).mean()
    neutral=-torch.log(idle[BATCH:]).mean()
    # The cue and role labels are consulted only AFTER recurrent processing.
    ll=events(w[:BATCH],read[:BATCH],positions,key)
    teach=either(ll,binder.kind in ("shown","paired"))
    total=emit+.30*ready+.40*neutral+TEACH*teach
    acc=(((selected*truth).mean(-1)>.5)|~known.bool()).all(-1)[:BATCH].sum()
    return total,torch.stack([a.detach() for a in (total,emit,ready,neutral,teach,acc)])


def exact(base,nets,example):
    info={}
    for k,row in nets.items():
        loss,values=objective(row.bank,example)
        g,h=torch.autograd.grad(loss,[row.bank.write.weight,row.bank.read.weight])
        assert all(torch.isfinite(z).all() and z.abs().sum()>0 for z in (g,h))
        initial=write_sequence(row.bank,example[0],B)[2]
        assert not (initial[:,:WORDS].amax(-1)>=LIMIT).any()
        info[k]=dict(grad=[float(g.norm()),float(h.norm())],neutral=True,loss=float(loss.detach()))
    return info


def train_batch(nets,opts,inputs,j):
    rate=arc(j,STEPS,RATE,80)
    rows=[]
    for k in TYPES:
        op=opts[k]
        op.zero_grad(set_to_none=True)
        op.param_groups[0]["lr"]=rate
        model=nets[k].bank
        loss,tally=objective(model,inputs)
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        op.step()
        rows.append(torch.cat((tally,grad.reshape(1))))
    return torch.stack(rows)


def fit(root,seed,family,device,stop,resume):
    folder=root/("v2tapestryfit"+family+str(seed))
    t0=time.monotonic()
    guard=Pace() if device=="cuda" else None
    if guard:
        guard.guard()
    base,nets,opts,cfg,data=assemble(root,seed,family,device)
    cfg["identical"]=exact(base,nets,lesson(base,data,0,device))
    print(seed,"checked",cfg["active"],[v["grad"] for v in cfg["identical"].values()],flush=True)
    identity=signature(cfg)
    if stop==0:
        return
    if not resume:
        folder.mkdir(exist_ok=False)
        store(folder/"settings.json",cfg)
    else:
        assert json.loads((folder/"settings.json").read_bytes())==cfg
        assert not (folder/"result.json").is_file()
    def save(step,history,elapsed):
        snap=dict(config=identity,step=step,metrics=history,elapsed=elapsed,
                  modules={k:net.bank.state_dict() for k,net in nets.items()},
                  opts={k:op.state_dict() for k,op in opts.items()},
                  random=torch.get_rng_state(),device=torch.cuda.get_rng_state() if guard else None,
                  hash=check(nets,opts))
        atomic(folder/f"u{step:04}.pt",lambda p:torch.save(snap,p))
    def restore(step):
        state=torch.load(folder/f"u{step:04}.pt",map_location="cpu",weights_only=True)
        assert state["config"]==identity and state["step"]==step
        for k in TYPES:
            nets[k].bank.load_state_dict(state["modules"][k])
            opts[k].load_state_dict(state["opts"][k])
        torch.set_rng_state(state["random"])
        if guard:
            torch.cuda.set_rng_state(state["device"])
        assert state["hash"]==check(nets,opts)
        return state["metrics"],state["elapsed"]
    def play(j):
        if guard:
            guard(None,None,None)
        batch=lesson(base,data,j-1,device)
        snap=train_batch(nets,opts,batch,j)
        return dict(update=j,answers=int((batch[2]!=0).sum()),markers=int(batch[1].sum()),
                    rate=arc(j,STEPS,RATE,80),scores=snap.cpu().tolist())
    begin=0
    old=0.
    history=[]
    if resume:
        begin=max(i for i in SAVE if (folder/f"u{i:04}.pt").is_file())
        history,old=restore(begin)
        assert begin<=stop
    t=time.monotonic()
    def elapsed():
        return old+time.monotonic()-t
    receipt=folder/"restart.json"
    for j in range(begin+1,stop+1):
        history.append(play(j))
        if j==110:
            first=history[-10:]
            target=check(nets,opts)
            prefix,_=restore(100)
            second=[play(k) for k in range(101,111)]
            assert prefix==history[:100] and first==second and target==check(nets,opts)
            rec=dict(config=identity,updates=[101,110],same=True,final=target,scores=signature(second))
            if receipt.exists():
                assert json.loads(receipt.read_bytes())==rec
            else:
                store(receipt,rec)
        if j==1 or j==110 or j%100==0:
            print(seed,j,round(elapsed(),2),[round(v[0],4) for v in history[-1]["scores"]],flush=True)
        if j in SAVE:
            save(j,history,elapsed())
    if stop<STEPS:
        return
    assert len(history)==STEPS and receipt.exists()
    paths={}
    for k in TYPES:
        path=folder/(k+".f32")
        if path.exists():
            assert digest(path)==raw_weights(nets[k].bank)
        else:
            weights(path,nets[k].bank)
        paths[k]=digest(path)
    assert raw_weights(base[0])==cfg["old"]["sha256"]
    summary=dict(frozen=True,config=identity,steps=STEPS,restart=digest(receipt),rows=history,
            seconds=elapsed(),total=time.monotonic()-t0,device=device,weights=paths,
            samples=guard.samples if guard else 0,peak=guard.max_seen if guard else 0,
            memory=torch.cuda.max_memory_allocated() if guard else 0,hash=check(nets,opts))
    store(folder/"result.json",summary)
    print(seed,"completed",round(elapsed(),2),summary["peak"],summary["hash"],flush=True)


def restore_model(root,family,seed,k):
    actor,port,proof=prepared(root,family+str(seed),"bare")
    if k=="parent":
        return actor,port,proof
    folder=root/("v2tapestryfit"+family+str(seed))
    cfg=json.loads((folder/"settings.json").read_bytes())
    record=json.loads((folder/"result.json").read_bytes())
    assert cfg["code"]==source() and cfg["old"]==proof and record["frozen"]
    assert record["steps"]==STEPS and record["config"]==signature(cfg)
    model=Weft(actor.net,Binder(k),actor.codec)
    artifact=folder/(k+".f32")
    assert digest(artifact)==record["weights"][k]
    assign(artifact,model.binder)
    assert raw_weights(model.binder)==record["weights"][k]
    actor.net=model.eval().requires_grad_(False)
    return actor,port,dict(proof,kind=k,parent=proof["sha256"],sha256=raw_weights(model),
                      drive=record["weights"][k],fit=record["config"])


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("family",choices=FAMILIES)
    cli.add_argument("seed",type=int,choices=(1,2,3))
    cli.add_argument("--device",choices=("cuda","cpu"),default="cpu")
    cli.add_argument("--stop",choices=(0,*SAVE),type=int,default=STEPS)
    cli.add_argument("--resume",action="store_true")
    args=cli.parse_args()
    fit(args.root,args.seed,args.family,args.device,args.stop,args.resume)
