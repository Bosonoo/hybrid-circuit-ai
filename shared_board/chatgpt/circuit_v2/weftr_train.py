"""WEFTR. Same frozen states and optimiser, varied statements and questions."""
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


def source():
    mods=("weftr_train weft_train weft_cases weftr_cases weftr_exam weft_cell quarters_cases quarters_train typecase_cell book_cell "
          "book_train book_rivet book_scan book_residual book_control spindle_load galley_local")
    return {k:digest(Path(__file__).with_name(k+".py")) for k in mods.split()}


def load_data(root,seed):
    folder=root/("v2weftrdata"+str(seed))
    cfg=json.loads((folder/"settings.json").read_bytes())
    assert cfg["seed"]==seed and cfg["held"]==exam()
    assert cfg["engine"]==digest(Path(__file__).with_name("weftr_cases.py"))
    inputs={}
    for k,goal in cfg["hashes"].items():
        f=folder/(k+".npy")
        assert digest(f)==goal
        a=np.load(f,allow_pickle=False)
        inputs[k]=torch.from_numpy(a).long().unflatten(0,(STEPS,B))
    assert set(inputs)=={"x","pos","pairs","target"}
    assert tuple(inputs["x"].shape)==(STEPS,B,LENGTH)
    assert (inputs["target"][:,:BATCH].sum(-1)>0).all() and not inputs["target"][:,BATCH:].any()
    prev=json.loads((root/("v2weftdata"+str(seed))/"settings.json").read_bytes())
    assert cfg["reference"]==signature(prev) and cfg["hashes"]["target"]==prev["hashes"]["target"]
    from weftr_exam import audit
    assert cfg["new"]==audit()
    return cfg,inputs


from weft_train import Fit,light,lesson,write_sequence,objective,exact,train_batch,check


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
    earlier=root/("v2weftfit"+family+str(seed))
    if (earlier/"settings.json").exists():
        original=json.loads((earlier/"settings.json").read_bytes())
        assert all(original[k]==v for k,v in cfg.items() if k not in ("code","course","device","precision","engine"))
    return (base,taps),nets,opts,cfg,data


def fit(root,seed,family,device,stop,resume):
    folder=root/("v2weftrfit"+family+str(seed))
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
    folder=root/("v2weftrfit"+family+str(seed))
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
