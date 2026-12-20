"""Equal candidate-drive budgets at 5M. Frozen RAIL and residual GRU parents."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
import time
import torch
from torch.nn import functional as F

sys.path.insert(0,str(Path(__file__).resolve().parent))
from book_train import setup,arc,atomic,store,assign,signature,digest,weights,trace_tensor,count
from galley_local import Pace
from quarters_cases import TICKS,STEPS,BATCH,exam
from quarters_train import SAVE,FILES,RATE,training_pair,load_data,raw_weights
from spindle_load import prepared

ROUTES=("briefbase","equalres")


def source():
    return {k:digest(Path(__file__).with_name(k+".py")) for k in
            (FILES+" quarterss_train book_control book_residual").split()}


class Candidate:
    def __init__(self,net,k):
        assert k in ROUTES
        self.net=net.requires_grad_(False)
        block=net.layers[-1].drive.weight if k==ROUTES[0] else net.blocks[-1].gate.weight_ih_l0
        self.d=net.d
        assert block.shape==(3*self.d,self.d)
        self.target=1 if k==ROUTES[0] else 2
        self.bank=torch.nn.ParameterList([block.requires_grad_(True)])
        self.before=block.detach().clone()
        self.inactive=torch.ones(3*self.d,1,dtype=torch.bool,device=block.device)
        self.inactive.chunk(3)[self.target].fill_(False)

    @torch.no_grad()
    def mask_gradient(self):
        self.bank[0].grad.masked_fill_(self.inactive,0.)

    @torch.no_grad()
    def finish(self):
        # AdamW decays even the rows whose gradient was masked.
        w=self.bank[0]
        w.copy_(torch.where(self.inactive,self.before,w))

    def unchanged(self):
        w=self.bank[0].detach()
        return torch.equal(torch.where(self.inactive,w,self.before),self.before)


def assemble(root,seed,device):
    info,data,lengths=load_data(root,seed)
    pairs={k:prepared(root,k+str(seed),"bare") for k in ROUTES}
    setup(device,seed)
    nets={}
    opts={}
    for k,(reader,port,proof) in pairs.items():
        assert info["alphabet"]==proof["alphabet"] and proof["sha256"]==raw_weights(reader.net)
        nets[k]=Candidate(reader.net.train().to(device),k)
        assert reader.net.d==256 and count(reader.net)==3*65536
        opts[k]=torch.optim.AdamW(nets[k].bank.parameters(),lr=RATE,betas=(.9,.95),weight_decay=.02,foreach=False)
    cfg=dict(seed=seed,old={k:p[2] for k,p in pairs.items()},active=65536,
             drive={k:v.target for k,v in nets.items()},steps=STEPS,save=list(SAVE),
             d=256,test=exam(),courses=info["course"],sha256=info["sha256"],
             batch=BATCH,ticks=TICKS,optimizer="AdamW",rate=RATE,warm=80,clip=1.,decay=.02,
             betas=[.9,.95],device=device,precision="float32",engine=str(torch.__version__),code=source())
    return nets,opts,cfg,data,lengths


def exact(nets,inputs):
    x,truth,mask=inputs
    proof={}
    for k,row in nets.items():
        y,state=row.net(x)
        with torch.no_grad():
            y2,_=row.net(x)
        assert torch.equal(y,y2) and row.unchanged() and torch.equal(row.before,row.bank[0])
        loss=F.cross_entropy(y[mask],truth[mask])
        g,=torch.autograd.grad(loss,[row.bank[0]])
        g=g.chunk(3)[row.target]
        assert torch.isfinite(g).all() and g.abs().sum()>0
        proof[k]=dict(logits=True,frozen=True,grad=float(g.norm()),loss=float(loss.detach()))
    return proof


def train_batch(nets,opts,inputs,step):
    x,truth,mask=inputs
    rate=arc(step,STEPS,RATE,80)
    numbers=[]
    for k in ROUTES:
        row=nets[k]
        opt=opts[k]
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]["lr"]=rate
        y,_=row.net(x)
        logit=y[mask]
        loss=F.cross_entropy(logit,truth[mask])
        loss.backward()
        row.mask_gradient()
        grad=torch.nn.utils.clip_grad_norm_(row.bank.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        row.finish()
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
    folder=root/("v2quarterssfit"+str(seed))
    t0=time.monotonic()
    guard=Pace() if device=="cuda" else None
    if guard:
        guard.guard()
    nets,opts,cfg,data,lengths=assemble(root,seed,device)
    cfg["identical"]=exact(nets,training_pair(data,lengths,0,device))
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
        assert all(row.unchanged() for row in nets.values())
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
        assert nets[k].unchanged() and not torch.equal(nets[k].before,nets[k].bank[0])
        path=folder/(k+".f32")
        if path.exists():
            assert digest(path)==raw_weights(nets[k].bank)
        else:
            weights(path,nets[k].bank)
        paths[k]=digest(path)
    summary=dict(config=identity,steps=STEPS,restart=digest(receipt),rows=history,
            seconds=elapsed(),total=time.monotonic()-t0,device=device,weights=paths,
            final={k:raw_weights(row.net) for k,row in nets.items()},
            samples=guard.samples if guard else 0,peak=guard.max_seen if guard else 0,
            memory=torch.cuda.max_memory_allocated() if guard else 0,hash=check(nets,opts))
    store(folder/"result.json",summary)
    print(seed,"completed",round(elapsed(),2),summary["peak"],summary["hash"],flush=True)


def restore_model(root,seed,k,adapt):
    assert k in ROUTES
    actor,port,proof=prepared(root,k+str(seed),"bare")
    assert raw_weights(actor.net)==proof["sha256"]
    if not adapt:
        return actor,port,proof
    folder=root/("v2quarterssfit"+str(seed))
    cfg=json.loads((folder/"settings.json").read_bytes())
    record=json.loads((folder/"result.json").read_bytes())
    assert cfg["code"]==source() and cfg["old"][k]==proof
    assert record["steps"]==STEPS and record["config"]==signature(cfg)
    model=Candidate(actor.net,k)
    artifact=folder/(k+".f32")
    assert digest(artifact)==record["weights"][k]
    assign(artifact,model.bank)
    assert raw_weights(model.bank)==record["weights"][k] and model.unchanged()
    assert raw_weights(actor.net)==record["final"][k]
    actor.net.eval().requires_grad_(False)
    # Preserve the parent's identity for the preceding-skill baseline. Store the
    # adapted weights separately so all scored material is tied to the new fit.
    return actor,port,dict(proof,sha256=record["final"][k],parent=proof["sha256"],drive=record["weights"][k],final=record["final"][k],fit=record["config"])


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("seed",type=int,choices=(1,2,3))
    cli.add_argument("--device",choices=("cuda","cpu"),default="cpu")
    cli.add_argument("--stop",choices=(0,*SAVE),type=int,default=STEPS)
    cli.add_argument("--resume",action="store_true")
    args=cli.parse_args()
    fit(args.root,args.seed,args.device,args.stop,args.resume)
