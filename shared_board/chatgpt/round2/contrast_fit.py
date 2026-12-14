"""F1R. Optimise whole replies with both possible contexts in each minibatch."""
from pathlib import Path
import argparse
import sys
import hashlib
import math
import time

import torch
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from contrasts import Contrasts
from refer_fit import start
from lessons import WORK,Q,load_json,save_json
from train import clock,put,setup
from pulse import count
from project import Spoken,StudioStream

UPDATES = 8000


def model(name,c,device):
    net,base = start(name,c,device,"F1")
    original = torch.load(WORK/f"W1R_{name}.pt",map_location="cpu",weights_only=True)
    assert base["parent"]==original["meta"]["practice"] and base["updates"]==4800
    net.wires.load_state_dict({"weight":original["model"]["wires.weight"]})
    net.wires.requires_grad_(False)
    net.to_voice.requires_grad_(True)
    return net,base


def batch(ds,table,seed,j,h):
    data,view,visible = ds.sample(seed,j)
    rng = np.random.default_rng([99127,seed,j])
    prob = np.array([.045]*6+[.01]*6+[.003]*16+[0.]*4,np.float32)
    noise = rng.random(data[:,:,:Q].shape,dtype=np.float32)<prob[:,None,None]
    noise[13:28:2] = noise[12:28:2]
    for a in (data,noise,*view,visible):
        h.update(a.tobytes())
    x = table[torch.as_tensor(data,device=table.device).long()]
    first = x[:,:,:Q,0]
    first.masked_fill_(torch.as_tensor(noise,device=table.device)&first.ne(0),1)
    return x,view.raster(visible,table.device)


def events(net,q,fixed,rgb,hard=False):
    # Same sensory inputs as in live inference. Batch the few nonblank
    # displays separately to avoid storing all 768 full-size RGB arrays.
    spoken = net.hear(q,weights=fixed)
    ids = q[...,0].long()
    w = net.wires(ids).tanh()
    total = (w.sum(-2)/ids.ne(0).sum(-1,keepdim=True).clamp_min(1).sqrt()).tanh()
    h = spoken.context.reshape(q.shape[0],q.shape[1],-1)
    z = net.command(torch.cat((.45*h,total,total),-1))[0].flatten(0,1)
    drive = net.to_hand(z)
    index = torch.arange(len(z),device=z.device).view(q.shape[:2])[-4:,-6:].flatten()
    blank = net.hand.sense(None,drive).appearance
    picture = net.hand.sense(rgb,drive[index]).appearance
    appearance = blank.index_copy(0,index,picture)
    context = net.voice(spoken.context,z,appearance)
    raw = net.original(q.flatten(0,1),context)
    _,_,voice,_ = net.edit(raw,context.reshape(q.shape[0],q.shape[1],-1),hard=hard)
    return spoken._replace(context=voice)


def loss(net,b):
    x,rgb = b
    fixed = net.physical()
    turn = events(net,x[:,:,:Q],fixed,rgb)
    gold = x[:,:,Q:].flatten(0,1)
    lp = net.logprob(turn,gold,fixed)
    word = -(lp*gold[...,0].ne(0)).sum(1).reshape(len(x),-1)
    return torch.stack((.9*word[:6].mean(),word[6:12].mean(),
                        2.5*word[12:28].mean(),word[28:,:16].mean(),1.4*word[28:,16:].mean()))


def fit(name,c,ds,table,device):
    stem = f"F1R_{name}"
    if (WORK/f"{stem}.pt").exists():
        print(stem,"already exists")
        return
    net,previous = model(name,c,device)
    seed = int(name[1])
    meta = dict(name=name,started=clock(),updates=0,trainable=count(net),total=sum(p.numel() for p in net.parameters()),
                state=sum(t.numel() for t in net.start(1)),milestones=[],parent=previous["practice"],
                restored=previous["parent"])
    print(clock(),stem,flush=True)
    groups = {}
    for k,p in net.named_parameters():
        if not p.requires_grad:
            continue
        mult = (.38 if k.startswith(("speak.","emit.","choice.")) else
                .30 if k.startswith("to_voice.") else .7 if k.startswith(("focus.","listen.")) else 1.)
        if k.endswith((".pair",".logit_g",".rest")):
            mult *= 4.
        groups.setdefault(mult,[]).append(p)
    opt = torch.optim.AdamW([dict(params=v,scale=k) for k,v in groups.items()],lr=.00175,
                            weight_decay=.001,fused=device=="cuda")
    running = torch.zeros(5,device=device)
    h = hashlib.blake2b(digest_size=12)
    t = time.perf_counter()
    for j in range(UPDATES):
        rate = .00175*min((j+1)/240.,1.)*(.03+.485*(1.+math.cos(math.pi*j/UPDATES)))
        for g in opt.param_groups:
            g["lr"] = g["scale"]*rate
        opt.zero_grad(set_to_none=True)
        terms = loss(net,batch(ds,table,seed,j,h))
        terms.sum().backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
        opt.step()
        running += terms.detach()
        if (j+1)%400==0:
            recent = (running/400).tolist()
            assert all(map(math.isfinite,recent))
            meta.update(ended=clock(),updates=j+1,practice=h.hexdigest(),elapsed=round(time.perf_counter()-t,3))
            meta["milestones"].append(dict(update=j+1,loss=[round(a,7) for a in recent]))
            running.zero_()
            if j+1==UPDATES:
                put(net,stem,meta)
            save_json(WORK/f"{stem}_train.json",meta)
            print(clock(),stem,j+1,flush=True)


def validate(c,ds,table,device):
    for seed in (1,2,3):
        for j in (1,253,7999):
            h = hashlib.blake2b()
            x,view = batch(ds,table,seed,j,h)
            assert x.shape[:3]==(32,24,32) and view.shape==(24,16384,3)
            assert x[:,:,Q:,0].eq(3).sum().item()==32*24
            assert (x[:,:,:Q,0].sum(2)>0).all()
            w = hashlib.blake2b()
            batch(ds,table,seed,j,w)
            assert h.digest()==w.digest()
    sizes = []
    for arm in "CG":
        net,base = model(arm+"1",c,device)
        sizes.append([count(net),sum(p.numel() for p in net.parameters())])
        assert base["state"]==sum(t.numel() for t in net.start(1)) and sizes[-1][1]==base["total"]
        value = loss(net,(x,view))
        value.sum().backward()
        for k,p in net.named_parameters():
            if p.requires_grad:
                assert p.grad is not None and p.grad.isfinite().all() and p.grad.abs().max()>0,k
            else:
                assert p.grad is None,k
        with torch.inference_mode():
            net.eval()
            agent = StudioStream(net,c)
            q = x[-4:,:,:Q]
            state = net.start(4)
            got = []
            for t,prompt in enumerate(q.unbind(1)):
                frame = None if t<18 else view[t-18::6]
                out,_ = net.listen_once(prompt[:,None],state,frame,agent.fixed,agent.command_fixed,agent.ink_fixed)
                got.append(out.context)
                state = out.state
            z = events(net,q,agent.fixed,view,True).context.reshape(4,24,-1)
            diff = (torch.stack(got,1)-z).abs()
            print("Max batched versus live difference",float(diff.max()))
            torch.testing.assert_close(torch.stack(got,1),z,atol=.0015,rtol=.0015)
        print(arm,sizes[-1],"checked frozen weights, streaming with actual screens, and gradients")
    assert all(abs(p/q-1.)<.01 for p,q in zip(*sizes))
    if device=="cuda":
        print("Peak MB",round(torch.cuda.max_memory_allocated()/2**20,1))


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names",nargs="+")
    ap.add_argument("--device",default="cuda")
    args = ap.parse_args()
    setup(args.device)
    if args.device=="cuda":
        # Use full precision for this practice. TF32 showed a .042
        # batch-vs-single discrepancy in the visual voice preflight.
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    d = load_json(WORK/"practice.json")
    c = Spoken(d)
    ds = Contrasts(d,c)
    table = torch.tensor(c.points(),device=args.device)
    if args.names==["check"]:
        validate(c,ds,table,args.device)
    else:
        for name in args.names:
            assert name in [a+b for a in "CG" for b in "123"]
            fit(name,c,ds,table,args.device)
