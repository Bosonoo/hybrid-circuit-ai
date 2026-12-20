"""Joint delayed word loss and optional assignment supervision on frozen states."""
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
from weft_cases import B,TURN,N,LENGTH,REGULAR
from weft_cell import (Weft,Binder,patches,alphabet_taps,sensory,last_voltage,integrate,norm,
   TYPES,H,WORDS,P,C,WIDTH,SEED,LIMIT,POWER)

FAMILIES=("balladlarge","briefbase","equalres")
RATE=.002
TEACH=.50


def source():
    mods=("weft_train weft_cases weft_cell quarters_cases quarters_train typecase_cell book_cell "
          "book_train book_rivet book_scan book_residual book_control spindle_load galley_local")
    return {k:digest(Path(__file__).with_name(k+".py")) for k in mods.split()}


def load_data(root,seed):
    folder=root/("v2weftdata"+str(seed))
    cfg=json.loads((folder/"settings.json").read_bytes())
    assert cfg["seed"]==seed and cfg["held"]==exam()
    assert cfg["engine"]==digest(Path(__file__).with_name("weft_cases.py"))
    inputs={}
    for k,goal in cfg["hashes"].items():
        f=folder/(k+".npy")
        assert digest(f)==goal
        a=np.load(f,allow_pickle=False)
        inputs[k]=torch.from_numpy(a).long().unflatten(0,(STEPS,B))
    assert set(inputs)=={"x","pos","pairs","target"}
    assert tuple(inputs["x"].shape)==(STEPS,B,LENGTH)
    assert (inputs["target"][:,:BATCH].sum(-1)>0).all() and not inputs["target"][:,BATCH:].any()
    return cfg,inputs


class Fit:
    def __init__(self,kind,binder):
        self.kind=kind
        self.bank=binder


def assemble(root,seed,family,device):
    info,data=load_data(root,seed)
    reader,_,proof=prepared(root,family+str(seed),"bare")
    assert proof["alphabet"]==info["alphabet"] and raw_weights(reader.net)==proof["sha256"]
    setup(device,seed)
    taps=tuple(z.to(device) for z in alphabet_taps(reader.codec))
    base=reader.net.to(device).eval()
    assert count(base)==0
    nets={}
    opts={}
    for k in TYPES:
        torch.manual_seed(185003+seed)
        binder=Binder(k).to(device)
        nets[k]=Fit(k,binder)
        opts[k]=torch.optim.AdamW(binder.parameters(),lr=RATE,betas=(.9,.95),weight_decay=.02,foreach=False)
    assert len({raw_weights(x.bank) for x in nets.values()})==1
    cfg=dict(seed=seed,family=family,old=proof,active=count(binder),initial=raw_weights(binder),
             names=list(TYPES),test=exam(),course=signature(info),width=WIDTH,word=P,slots=WORDS,
             trace=N,code_width=C,code_seed=SEED,pulse=LIMIT,gain=POWER,steps=STEPS,teacher=TEACH,
             batch=B,regular=REGULAR,optimizer="AdamW",rate=RATE,warm=80,clip=1.,decay=.02,
             betas=[.9,.95],device=device,precision="float32",engine=str(torch.__version__),
             code=source(),save=list(SAVE))
    return (base,taps),nets,opts,cfg,data


@torch.no_grad()
def light(body,taps,x,pos):
    # All sensors precede the response. Index is a function of boundary
    # contacts alone. Frozen products can be shared by the four controls.
    n=len(x)
    m=pos.size(1)
    v,_=last_voltage(body,x,body.initial(n))
    stream=sensory(body,*taps,x,v)
    lane=torch.arange(n,device=x.device)
    earlier=pos[:,:,:-1]
    hot=stream[lane[:,None,None],earlier]
    hot=hot*(earlier!=0)[...,None]
    end=norm(v)[lane[:,None],pos[:,:,-1],:H]
    end=end*(pos[:,:,-1]!=0)[...,None]
    frames=hot.reshape(n*m,N,WIDTH)
    data=patches(frames,taps[1][3])
    return frames,end.reshape(n*m,H),data


def lesson(base,inputs,i,device):
    x=inputs["x"][i]
    pos=inputs["pos"][i]
    width=int(pos[:,:,-1].max())+1
    feature=light(*base,x[:,:width].to(device),pos.to(device))
    teacher=inputs["pairs"][i].to(device).float()
    expected=inputs["target"][i].to(device)
    return feature,teacher,expected,base[1][1]


def write_sequence(binder,feature,batch):
    board,end,data=feature
    steps=len(board)//batch
    v,k,r=binder.proposal(board,end,data)
    hidden=v.new_zeros(batch,WORDS,P*C)
    vals=[z.unflatten(0,(batch,steps)).unbind(1) for z in (v,k,data[-1])]
    for voting,keep,patterns in zip(*vals,strict=True):
        hidden=integrate(hidden,voting,keep,patterns)
    return v.unflatten(0,(batch,steps)),hidden,r.reshape(batch,steps,-1)[:,-1]


def objective(binder,inputs):
    feat,teacher,targets,code=inputs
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
    # Demonstrated words get at least one strong proposal. No row identity
    # is supplied. Penalise unrequested deposits in the same units.
    mass=w.square().sum(2)
    likelihood=-(mass.clamp(1.e-10,1.).log()*teacher).sum()/teacher.sum().clamp_min(1.)
    unwanted=((1.-teacher)*w.sum(2)).sum(-1).mean()
    teach=likelihood+unwanted
    total=emit+.30*ready+.40*neutral+float(binder.kind in ("shown","paired"))*TEACH*teach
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


def check(nets,opts):
    h=sha256()
    for k in TYPES:
        for p in nets[k].bank.parameters():
            trace_tensor(h,p)
            for _,t in sorted(opts[k].state.get(p,{}).items()):
                trace_tensor(h,t)
    return h.hexdigest()


def fit(root,seed,family,device,stop,resume):
    folder=root/("v2weftfit"+family+str(seed))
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
    folder=root/("v2weftfit"+family+str(seed))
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
