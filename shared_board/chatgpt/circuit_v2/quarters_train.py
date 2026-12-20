"""Train only existing conductance projections and a possible restriction on writing."""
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
from quarters_cell import Quarters
from quarters_cases import TICKS,STEPS,BATCH,ROUTES,exam
from spindle_load import prepared
from galley_run import state_distance

SAVE=(100,400,800,1200)
FILES=("quarters_train quarters_cases quarters_cell spindle_load spindle_train refrain_cell "
       "book_rivet book_scan book_pledge book_glint book_train book_cell book_affix galley_local")
RATE=.0015


def source():
    return {k:digest(Path(__file__).with_name(k+".py")) for k in FILES.split()}


def load_data(root,seed):
    folder=root/("v2quartersdata"+str(seed))
    cfg=json.loads((folder/"settings.json").read_bytes())
    assert cfg["seed"]==seed and cfg["steps"]==STEPS and cfg["test"]==exam()
    assert cfg["code"]==digest(Path(__file__).with_name("quarters_cases.py"))
    raw=folder/"stream.u16"
    assert cfg["sha256"]==digest(raw)
    numbers=np.fromfile(raw,dtype="<u2").reshape(STEPS,BATCH,TICKS+1)
    lengths=(numbers!=0).sum(2).max(1)
    assert np.all(numbers[:,:,0]==0) and np.all(numbers.max(2)>=4099)
    return cfg,torch.from_numpy(numbers.astype(np.int64)),lengths


def rootmodel(root,seed):
    return prepared(root,"balladlarge"+str(seed),"once")


def assemble(root,seed,device):
    info,data,lengths=load_data(root,seed)
    base,port,proof=rootmodel(root,seed)
    assert proof["alphabet"]==info["alphabet"]
    setup(device,seed)
    nets={k:Quarters(base.net,k).train().to(device) for k in ROUTES}
    base.net.to(device)
    n=proof["count"]
    training={k:count(net) for k,net in nets.items()}
    size={k:sum(p.numel() for p in net.parameters()) for k,net in nets.items()}
    assert all(v==n+4*base.net.d for v in size.values())
    assert len({v.layers[0].drive.weight.data_ptr() for v in nets.values()})==1
    assert len({v.bank.contacts.weight.data_ptr() for v in nets.values()})==4
    opts={k:torch.optim.AdamW([p for p in net.bank.parameters() if p.requires_grad],
              lr=RATE,betas=(.9,.95),weight_decay=.02,foreach=False) for k,net in nets.items()}
    cfg=dict(seed=seed,old=n,all=size,active=training,
             effective={k:v-3*base.net.d*(k=="common") for k,v in training.items()},
             d=base.net.d,test=exam(),courses=info["course"],sha256=info["sha256"],
             weights=proof["sha256"],links=6144,panel=6144,batch=BATCH,ticks=TICKS,
             steps=STEPS,optimizer="AdamW",rate=RATE,warm=80,clip=1.,decay=.02,
             betas=[.9,.95],device=device,precision="float32",engine=str(torch.__version__),
             code=source(),save=list(SAVE),gate="min(1,2sigmoid) left derivative",coupling=.25)
    return base.net,nets,opts,cfg,data,lengths


def training_pair(data,lengths,j,device):
    width=int(lengths[j])
    seq=data[j,:,:width+1].to(device)
    x=(seq[:,:-1]&4095).contiguous()
    label=seq[:,1:]
    return x,(label&4095).contiguous(),(label>=4096).contiguous()


def exact(base,nets,inputs):
    x,truth,mask=inputs
    prefix=nets["row"].prefix(x,base.initial(BATCH))
    with torch.no_grad():
        reference,state=base(x)
    proof={}
    for k,net in nets.items():
        y,tail=net.suffix(prefix)
        with torch.no_grad():
            direct,end=net(x)
        assert torch.equal(reference,direct) and state_distance(state,end)==0
        assert torch.equal(y,direct) and torch.equal(tail[0],end[-2][0])
        loss=F.cross_entropy(y[mask],truth[mask])
        probes=[net.bank.rate.weight]
        if k!="row":
            probes.append(net.bank.enable.weight)
        grads=torch.autograd.grad(loss,probes)
        assert all(torch.isfinite(p).all() and p.abs().sum()>0 for p in grads)
        proof[k]=dict(logits=True,bank=True,grad=[float(g.norm()) for g in grads],loss=float(loss.detach()))
    return proof


def train_batch(nets,opts,inputs,step):
    x,truth,mask=inputs
    prefix=nets["row"].prefix(x,nets["row"].initial(BATCH))
    rate=arc(step,STEPS,RATE,80)
    numbers=[]
    for k in ROUTES:
        model=nets[k]
        opt=opts[k]
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]["lr"]=rate
        y,_=model.suffix(prefix)
        logit=y[mask]
        loss=F.cross_entropy(logit,truth[mask])
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(model.bank.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        numbers.append(torch.stack((loss.detach(),grad,(logit.detach().argmax(-1)==truth[mask]).sum())))
    return torch.stack(numbers)


def check(nets,opts):
    h=sha256()
    for k in ROUTES:
        for p in nets[k].bank.parameters():
            trace_tensor(h,p)
            for _,t in sorted(opts[k].state.get(p,{}).items()):
                trace_tensor(h,t)
    return h.hexdigest()


def fit(root,seed,device,stop,resume):
    folder=root/("v2quartersfit"+str(seed))
    t0=time.monotonic()
    guard=Pace() if device=="cuda" else None
    if guard:
        guard.guard()
    base,nets,opts,cfg,data,lengths=assemble(root,seed,device)
    cfg["identical"]=exact(base,nets,training_pair(data,lengths,0,device))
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
        for k in ROUTES:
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
        batch=training_pair(data,lengths,j-1,device)
        snap=train_batch(nets,opts,batch,j)
        return dict(update=j,answers=int(batch[2].sum()),width=batch[0].size(1),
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
    for k in ROUTES:
        path=folder/(k+".f32")
        if path.exists():
            assert digest(path)==raw_weights(nets[k].bank)
        else:
            weights(path,nets[k].bank)
        paths[k]=digest(path)
    summary=dict(config=identity,steps=STEPS,restart=digest(receipt),rows=history,
            seconds=elapsed(),total=time.monotonic()-t0,device=device,weights=paths,
            samples=guard.samples if guard else 0,peak=guard.max_seen if guard else 0,
            memory=torch.cuda.max_memory_allocated() if guard else 0,hash=check(nets,opts))
    store(folder/"result.json",summary)
    print(seed,"completed",round(elapsed(),2),summary["peak"],summary["hash"],flush=True)


def raw_weights(net):
    h=sha256()
    for v in net.parameters():
        h.update(v.detach().cpu().numpy().astype("<f4",copy=False).tobytes())
    return h.hexdigest()


def restore_model(root,seed,route):
    actor,port,proof=rootmodel(root,seed)
    if route=="parent":
        return actor,port,proof
    folder=root/("v2quartersfit"+str(seed))
    cfg=json.loads((folder/"settings.json").read_bytes())
    record=json.loads((folder/"result.json").read_bytes())
    assert cfg["code"]==source() and cfg["weights"]==proof["sha256"]
    assert record["steps"]==STEPS and record["config"]==signature(cfg)
    model=Quarters(actor.net,route)
    artifact=folder/(route+".f32")
    assert digest(artifact)==record["weights"][route]
    # Flat export includes the row arm's inert projection too.
    model.bank.requires_grad_(True)
    assign(artifact,model.bank)
    assert raw_weights(model.bank)==record["weights"][route]
    actor.net=model.eval().requires_grad_(False)
    return actor,port,dict(proof,route=route,bank=record["weights"][route],fit=record["config"])


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("seed",type=int,choices=(1,2,3))
    cli.add_argument("--device",choices=("cuda","cpu"),default="cpu")
    cli.add_argument("--stop",choices=(0,*SAVE),type=int,default=STEPS)
    cli.add_argument("--resume",action="store_true")
    args=cli.parse_args()
    fit(args.root,args.seed,args.device,args.stop,args.resume)
