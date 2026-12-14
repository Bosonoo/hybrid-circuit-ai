"""H1 practice. No internal supervision. The hand and speaker are reused unchanged."""
import argparse
import hashlib
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))

from alias_model import Linked,base
from associations import Links,advance,WIDTH
from alias_practice import Course,B,T,ALIAS
from project import Spoken
from lessons import WORK,load_json,save_json,Q
from pulse import count
from train import clock,setup,put

STEPS = 6000


def batch(task,table,j,seed,h):
    rows,view,visible,position,act,velocity = task.sample(j,seed)
    for x in (rows,*view,visible,position,act,velocity):
        h.update(x.tobytes())
    device = table.device
    x = table[torch.as_tensor(rows,device=device).long()]
    rgb = view.raster(visible,device)
    return (x,rgb,*(torch.as_tensor(t,device=device) for t in (position,act,velocity)))


@torch.no_grad()
def earlier(net,q,last,fixed):
    # Every earlier tensor is frozen. Batch all messages with a single
    # terminal colour frame in each stream and blank screens elsewhere.
    n,t = q.shape[:2]
    spoken = net.hear(q,weights=fixed)
    ids = q[...,0].long()
    x = net.wires(ids).tanh()
    total = (x.sum(-2)/ids.ne(0).sum(-1,keepdim=True).clamp_min(1).sqrt()).tanh()
    h = spoken.context.reshape(n,t,-1)
    z = net.command(torch.cat((.45*h,total,total),-1))[0].flatten(0,1)
    drive = net.to_hand(z)
    end = slice(t-1,None,t)
    appearance = net.hand.sense(None,drive).appearance
    appearance[end] = net.hand.sense(last,drive[end]).appearance
    context = net.voice(spoken.context,z,appearance)
    raw = net.original(q.flatten(0,1),context)
    _,_,voice,_ = net.edit(raw,context.reshape(n,t,-1),hard=True)
    return spoken,voice,z,x


def ensemble(net,q,last,fixed):
    spoken,old,z,x = earlier(net,q,last,fixed)
    control = net.relations(x,q,net.pos,spoken.context[:,:net.widths[1]])
    joined = torch.lerp(old,control.voice,control.amount)
    pos = slice(q.shape[1]-1,None,q.shape[1])
    # Match the exact arithmetic and operation ordering of the live hand.
    intention = z[pos]+control.amount[pos]*(control.signal[pos]-z[pos])
    view = net.hand.sense(last,net.to_hand(intention))
    return spoken._replace(context=joined),view,control.links


def objective(net,sample):
    x,rgb,hand,act,velocity = sample
    fixed = net.physical()
    turn,goal,_ = ensemble(net,x[:,:,:Q],rgb,fixed)
    target = x[:,:,Q:].flatten(0,1)
    nll = -(net.logprob(turn,target,fixed)*target[...,0].ne(0)).sum(1).reshape(len(x),-1)
    m,v,_ = net.hand.step(goal,hand)
    hit = F.binary_cross_entropy_with_logits(m,act)
    move = (v-velocity).square().mean()/36.
    # Weigh those requests most heavily whose answers can't come from
    # the message on its own. There is still no label for any internal role.
    return torch.stack((.20*nll[:ALIAS,:-2].mean(),nll[:ALIAS,-2].mean(),
                        .5*nll[:ALIAS,-1].mean(),.35*nll[ALIAS:].mean(),2.*hit,32.*move))


def fit(name,c,ds,table,device,source,updates=STEPS,prefix="H1",
        build=base,loss=objective,rate=.0028):
    seed = int(name[1])
    stem = prefix+"_"+name
    if (WORK/f"{stem}.pt").exists():
        print(stem,"already exists")
        return
    net,previous = build(name,c,device,source)
    net.train()
    assert all(k.startswith("relations.")==p.requires_grad for k,p in net.named_parameters())
    meta = dict(started=clock(),name=name,previous=source,parent=previous["practice"],
                total=sum(p.numel() for p in net.parameters()),state=sum(t.numel() for t in net.start(1)),
                trainable=count(net),milestones=[],updates=0)
    if "model_hash" in previous:
        meta["model_parent"] = previous["model_hash"]
    print(clock(),stem,meta["trainable"],flush=True)
    groups = {}
    for k,p in net.named_parameters():
        if not p.requires_grad:
            continue
        mult = 4. if k.endswith((".pair",".logit_g",".rest")) else 1.
        groups.setdefault(mult,[]).append(p)
    opt = torch.optim.AdamW([dict(params=v,scale=k) for k,v in groups.items()],lr=rate,
                            weight_decay=.002,fused=device=="cuda")
    total = 0.
    h = hashlib.blake2b(digest_size=12)
    ts = time.perf_counter()
    for j in range(updates):
        lr = rate*min(1.,(j+1)/140.)*(.08+.46*(1.+math.cos(math.pi*j/updates)))
        for g in opt.param_groups:
            g["lr"] = lr*g["scale"]
        opt.zero_grad(set_to_none=True)
        terms = loss(net,batch(ds,table,j,seed,h))
        terms.sum().backward()
        torch.nn.utils.clip_grad_norm_(net.relations.parameters(),2.)
        opt.step()
        total = total+terms.detach()
        if (j+1)%300==0:
            recent = (total/300.).tolist()
            assert all(map(math.isfinite,recent))
            meta.update(ended=clock(),updates=j+1,practice=h.hexdigest(),elapsed=round(time.perf_counter()-ts,3))
            meta["milestones"].append(dict(step=j+1,loss=[round(x,7) for x in recent]))
            total = 0.
            if j+1==updates:
                put(net,stem,meta)
            save_json(WORK/f"{stem}_train.json",meta)
            print(clock(),stem,j+1,flush=True)


def algebra():
    torch.manual_seed(49024)
    keys,values = [F.normalize(torch.randn(4,13,WIDTH,dtype=torch.float64),dim=-1) for _ in range(2)]
    writes = torch.rand(4,13,1,dtype=torch.float64)
    eye = torch.eye(WIDTH,dtype=torch.float64).expand(len(keys),-1,-1)
    l = Links(eye,torch.zeros_like(eye))
    for x,y,g in zip(keys.unbind(1),values.unbind(1),writes.unbind(1)):
        l = advance(x,y,g,l)
    a = keys.transpose(1,2) @ (writes*keys)+.025*eye
    b = keys.transpose(1,2) @ (writes*values)
    torch.testing.assert_close(l.coupling,torch.linalg.solve(a,b),atol=1e-12,rtol=1e-12)
    torch.testing.assert_close(l.metric,torch.linalg.solve(a,.025*eye),atol=1e-12,rtol=1e-12)
    print("Online plasticity checked against closed form")


def check(task,c,table,device,build=base,agent=Linked,source="I1R",loss=objective):
    algebra()
    sizes = []
    for seed in (1,2,3):
        for j in (0,900,3001):
            h,k = [hashlib.blake2b() for _ in range(2)]
            sample = batch(task,table,j,seed,h)
            batch(task,table,j,seed,k)
            assert k.digest()==h.digest()
            assert sample[0].shape[:3]==(B,T,32)
    for arm in "CG":
        net,prior = build(arm+"1",c,device,source)
        net.train()
        sizes.append((count(net),sum(p.numel() for p in net.parameters())))
        value = loss(net,sample)
        value.sum().backward()
        for k,p in net.named_parameters():
            if k.startswith("relations."):
                assert p.grad is not None and p.grad.isfinite().all() and p.grad.abs().max()>0,k
            else:
                assert p.grad is None and not p.requires_grad
        with torch.inference_mode():
            net.eval()
            system = agent(net,c)
            x,rgb = sample[0][:4,:,:Q],sample[1][:4]
            batched,eye,final = ensemble(net,x,rgb,system.fixed)
            s = net.start(len(x))
            states = []
            for i,line in enumerate(x.unbind(1)):
                frame = rgb if i==x.shape[1]-1 else None
                turn,last = net.listen_once(line[:,None],s,frame,system.fixed,system.command_fixed,system.ink_fixed)
                s = turn.state
                states.append(turn.context)
            fast = [batched.context,*final,eye.appearance,eye.point,eye.request]
            live = [torch.stack(states,1).flatten(0,1),*s.links,last.appearance,last.point,last.request]
            for a,b in zip(fast,live):
                torch.testing.assert_close(a,b,atol=.001,rtol=.001)
            assert sum(v.numel() for v in s)==4*sum(v.numel() for v in net.start(1))
        print(arm,sizes[-1],"connected gradients, frozen parent and online equivalence checked")
    assert all(abs(a/b-1.)<.01 for a,b in zip(*sizes))
    if device=="cuda":
        print("Peak allocated MB",round(torch.cuda.max_memory_allocated()/2**20))


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names",nargs="+")
    ap.add_argument("--device",default="cuda")
    ap.add_argument("--source",default="I1R")
    args = ap.parse_args()
    setup(args.device)
    if args.device=="cuda":
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    d = load_json(WORK/"practice.json")
    c = Spoken(d)
    ds = Course(d,c)
    table = torch.tensor(c.points(),device=args.device)
    if args.names==["check"]:
        check(ds,c,table,args.device,source=args.source)
    else:
        for name in args.names:
            assert name in [a+s for a in "CG" for s in "123"]
            fit(name,c,ds,table,args.device,args.source)
