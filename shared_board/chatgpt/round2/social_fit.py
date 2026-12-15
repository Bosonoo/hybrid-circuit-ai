"""Q1. Rehearsal in the same agent. All new supervision is through spoken answers."""
import argparse
import hashlib
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))

from alias_model import Linked,load
from alias_fit import batch as links_batch
from alias_practice import Course,ALIAS
from mix_fit import FROZEN
from practice_mix import PracticeMix,OLD
from social_course import Practice
from project import Spoken
from pulse import count
from train import clock,setup,put
from lessons import WORK,load_json,save_json,Q
from assemble import digest

STEPS = 12000
BLOCK = ("chat","chat","mix","chat","links","mix")
GROUP = 32
T = 24


class School:
    def __init__(self,d,c,device,course=Course,practice=Practice):
        self.mix = PracticeMix(d,c,device)
        self.chains = course(d,c)
        self.new = practice(d,c)
        assert not self.new.outside
        self.table = torch.as_tensor(c.points(),device=device)
        self.device = device

    def chat(self,j,seed):
        rng = np.random.default_rng([418472,seed,j])
        true = self.new.sample(rng,GROUP)
        both = self.new.ordinary(rng,(GROUP+8,T))
        old = self.mix.normal[rng.integers(len(self.mix.normal),size=(GROUP,T))]
        before = rng.random((GROUP,T))<.75
        # Use ordinary exchanges alongside the script. Random gaps may
        # surround introductions, the greeting, choice and follow-ups.
        # In one third of groups keep all twelve adjacent from the start.
        at = np.tile(np.arange(12),(GROUP,1))
        for start in range(0,GROUP,4):
            x = slice(start,start+4)
            visit = rng.integers(3)
            if visit==1 and j>400:
                at[x,8:] += int(rng.integers(1,T-11))
            elif visit==2 and j>1400:
                at[x] = np.sort(rng.choice(T,12,replace=False))
            both[x] = np.where(before[x,:,None],old[x],both[x])
            both[x] = both[start]
        both[np.arange(GROUP)[:,None],at] = true
        rate = .01 if j<900 else .035
        noise = rng.random((len(both),T,Q))<rate
        noise[GROUP:] = rng.random((8,T,Q))<.075
        noise[:GROUP] = np.repeat(noise[:GROUP:4],4,axis=0)
        return both,at,noise

    def sample(self,mode,j,seed,h):
        if mode=="mix":
            return self.mix.batch(self.table,seed,j+27000,h)
        if mode=="links":
            return links_batch(self.chains,self.table,j+27500,seed,h)
        rows,at,noise = self.chat(j,seed)
        for v in (rows,at,noise):
            h.update(v.tobytes())
        tensor = lambda v:torch.as_tensor(v,device=self.device)
        x = self.table[tensor(rows).long()]
        raw = x[:,:,:Q,0]
        raw.masked_fill_(tensor(noise)&raw.ne(0),1)
        return x,tensor(at)


def practice(name,c,device,source,loader=load,frozen=FROZEN):
    net,meta = loader(name,c,device,source)
    for k,v in net.named_parameters():
        v.requires_grad_(k!="slow" and not k.startswith(frozen))
    return net.train(),meta


def short_stream(net,q,fixed):
    # Same causal update as SlowPulse. Limit powers of the triangular
    # matrix to a six-message block. Long identical runs of high gates
    # otherwise lose precision through cancellation in float32. Carry
    # the real voltage and matrix with gradients through every boundary.
    state = None
    pieces = []
    for part in q.split(6,dim=1):
        t = net.hear(part,state,fixed,save=True)
        state = t.state
        pieces.append(t)
    def join(k):
        parts = [getattr(v,k) for v in pieces]
        return torch.cat([p.reshape(len(q),-1,*p.shape[1:]) for p in parts],1).flatten(0,1)
    return t._replace(context=join("context"),spelling=join("spelling"),
                      key=torch.cat([v.key for v in pieces],2),
                      write=torch.cat([v.write for v in pieces],2),select=join("select"))


def joint(net,q,fixed,frames=None,index=None,hard=False):
    """Time-parallel version of listen_once. Causal within each stream."""
    n,t = q.shape[:2]
    heard = short_stream(net,q,fixed)
    ids = q[...,0].long()
    x = net.wires(ids).tanh()
    total = (x.sum(-2)/ids.ne(0).sum(-1,keepdim=True).clamp_min(1).sqrt()).tanh()
    h = heard.context.reshape(n,t,-1)
    z = net.command(torch.cat((.45*h,total,total),-1))[0].flatten(0,1)
    drive = net.to_hand(z)
    blank = net.hand.sense(None,drive).appearance
    eye = None
    if index is not None:
        glass = net.hand.sense(frames,drive[index])
        blank = blank.index_copy(0,index,glass.appearance)
    speak = net.voice(heard.context,z,blank)
    raw = net.original(q.flatten(0,1),speak)
    aim,call,old,page = net.edit(raw,speak.reshape(n,t,-1),hard=hard)
    r = net.relations(x,q,net.pos,heard.context[:,:net.widths[1]])
    if index is not None:
        final = z[index]+r.amount[index]*(r.signal[index]-z[index])
        eye = net.hand.sense(frames,net.to_hand(final))
    voice = torch.lerp(old,r.voice,r.amount)
    return heard._replace(context=voice),eye,aim,call,r,page


def feed(mode,b):
    if mode=="mix":
        return b.terms,b.frames,b.index
    if mode=="links":
        x,frame = b[:2]
        return x,frame,torch.arange(x.shape[1]-1,len(x)*x.shape[1],x.shape[1],device=x.device)
    return b[0],None,None


def objective(net,mode,b,forward=joint):
    terms,rgb,ix = feed(mode,b)
    fixed = net.physical()
    turn,eye,aim,call,_,_ = forward(net,terms[:,:,:Q],fixed,rgb,ix)
    target = terms[:,:,Q:].flatten(0,1)
    scores = net.logprob(turn,target,fixed)
    nll = -(scores*target[...,0].ne(0)).sum(1).reshape(len(terms),-1)
    if mode=="chat":
        # No targets for names, switch points, movement or internal gates.
        # Put extra weight on complete replies that depend on earlier turns.
        story = nll[:GROUP].gather(1,b[1])
        return .32*nll.mean()+.7*story.mean()+.7*story[:,[5,8,9,10,11]].mean()+.2*nll[GROUP:].mean()
    if mode=="links":
        xy,move,v = b[2:]
        a,speed,_ = net.hand.step(eye,xy)
        changes = F.binary_cross_entropy_with_logits(a,move)
        error = (speed-v).square().mean()/36.
        return (.2*nll[:ALIAS,:-2].mean()+nll[:ALIAS,-2].mean()+.5*nll[:ALIAS,-1].mean()+
                .35*nll[ALIAS:].mean()+2.*changes+32.*error)
    a,speed,_ = net.hand.step(eye,b.pos)
    act = F.binary_cross_entropy_with_logits(a,b.moves)
    emphasis = 1.+5./(1.+b.velocity.square().sum(-1))
    velocity = ((speed-b.velocity).square().mean(-1)*emphasis).mean()/36.
    gate = F.binary_cross_entropy_with_logits(call,b.wants)
    plan = net.ink.paint(aim[b.taps]).reshape(len(b.taps),-1,4)
    error = plan[:,:,:2]-b.paths
    dist = error.square().mean(-1)
    first = (b.signals[:,:,1]-F.pad(b.signals[:,:-1,1],(1,0))).clamp_min(0.)
    sharp = (dist.square().mean(1)+1.e-12).sqrt().mean()
    movement = (100.*dist.mean()+40.*sharp+110.*(dist*first).sum()/first.sum()
                +16.*error.diff(dim=1).square().mean())
    contact = F.binary_cross_entropy_with_logits(plan[:,:,2:],b.signals)
    return (.65*nll[:6].mean()+nll[6:12].mean()+1.8*nll[12:OLD].mean()+
            1.6*nll[OLD:].mean()+1.4*act+24.*velocity+2.*gate+movement+contact)

def multiplier(k):
    a = .55
    if k.startswith(("think.","plastic.")):
        a = 1.
    if k.startswith(("speak.","emit.","choice.")):
        a = .57
    if k.startswith(("command.","to_voice.","edit.","relations.")):
        a = .16
    if k.startswith(("edit.tune.","edit.favour.","edit.key.","relations.attention.")):
        a = .05
    if k.endswith((".pair",".logit_g",".rest")):
        a *= 4.
    return a


def fit(name,c,ds,device,source,updates=STEPS,prefix="Q1",loader=load,
        factors=multiplier,rate=.00115,objective_fn=objective,block=BLOCK,frozen=FROZEN,addition=None):
    seed = int(name[1])
    stem = prefix+"_"+name
    if (WORK/f"{stem}.pt").exists():
        print(stem,"already present")
        return
    net,prior = practice(name,c,device,source,loader,frozen)
    meta = dict(started=clock(),name=name,previous=source,parent=prior["practice"],
                total=sum(v.numel() for v in net.parameters()),trainable=count(net),
                state=sum(v.numel() for v in net.start(1)),model_parent=digest(net.state_dict()),
                updates=0,milestones=[])
    if addition is None:
        assert meta["total"]==prior["total"]
    else:
        addition(net,prior,meta)
    assert meta["state"]==prior["state"]
    print(clock(),stem,meta["trainable"],flush=True)
    groups = {}
    for k,v in net.named_parameters():
        if v.requires_grad:
            groups.setdefault(factors(k),[]).append(v)
    opt = torch.optim.AdamW([dict(params=v,scale=k) for k,v in groups.items()],lr=rate,
                            weight_decay=.0007,fused=device=="cuda")
    h = hashlib.blake2b(digest_size=12)
    start = time.perf_counter()
    total = {}
    assert updates%300==300%len(block)==0
    for j in range(updates):
        lr = rate*min(1.,(j+1)/220.)*(.025+.4875*(1.+math.cos(math.pi*j/updates)))
        for g in opt.param_groups:
            g["lr"] = lr*g["scale"]
        mode = block[j%len(block)]
        opt.zero_grad(set_to_none=True)
        value = objective_fn(net,mode,ds.sample(mode,j,seed,h))
        value.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.5)
        opt.step()
        total[mode] = total.get(mode,0.)+value.detach()
        if (j+1)%300==0:
            mean = {k:round(float(v)/(300*block.count(k)/len(block)),8) for k,v in total.items()}
            assert all(map(math.isfinite,mean.values()))
            total.clear()
            meta.update(ended=clock(),updates=j+1,practice=h.hexdigest(),
                        elapsed=round(time.perf_counter()-start,3))
            meta["milestones"].append(dict(step=j+1,loss=mean))
            if j+1==updates:
                orig,check = loader(name,c,"cpu",source)
                fixed = {k for k,p in net.named_parameters() if not p.requires_grad}
                params = net.state_dict()
                assert prior==check and all(torch.equal(v,params[k].cpu()) for k,v in orig.state_dict().items()
                                            if k in fixed)
                meta["model_hash"] = digest(params)
                put(net,stem,meta)
            save_json(WORK/f"{stem}_train.json",meta)
            print(clock(),stem,j+1,flush=True)


def check(ds,c,device,source,loader=load,agent=Linked,objective_fn=objective):
    for s in range(1,4):
        for i in (0,798,2200,STEPS-2):
            raw,at,mask = ds.chat(i,s)
            assert raw.shape==(40,24,32) and raw.min()>=0
            assert (raw[:,:,Q:]==1).sum()==len(raw)*T
            for r in range(0,GROUP,4):
                group = raw[r:r+4]
                for j,cause in enumerate(([7],[4],[4,7]),1):
                    ix = np.where((group[j,:,:Q]!=group[0,:,:Q]).any(-1))[0]
                    assert list(ix)==sorted(at[r,cause])
                    assert np.array_equal(mask[r],mask[r+j])
    print("Matched histories verified")
    sizes = []
    for a in "CG":
        net,_ = practice(a+"1",c,device,source,loader)
        sizes.append((count(net),sum(v.numel() for v in net.parameters())))
        for mode in ("mix","links","chat"):
            h,twin = [hashlib.blake2b() for _ in range(2)]
            b = ds.sample(mode,3200,1,h)
            ds.sample(mode,3200,1,twin)
            assert h.hexdigest()==twin.hexdigest()
            loss = objective_fn(net,mode,b)
            assert loss.isfinite()
            loss.backward()
            with torch.inference_mode():
                system = agent(net.eval(),c)
                values,frames,index = feed(mode,b)
                q = values[:,:,:Q]
                turn,eye,aim,call,r,page = joint(net,q,system.fixed,frames,index,True)
                n,length = q.shape[:2]
                slots = {} if index is None else {v:j for j,v in enumerate(index.tolist())}
                ids = torch.arange(n-4,n,device=device)
                state = net.start(4)
                grey = q.new_zeros(128**2,3,dtype=torch.float32)
                for j in range(length):
                    off = [i*length+j for i in range(n-4,n)]
                    rgb = torch.stack([frames[slots[v]] if v in slots else grey for v in off])
                    cur,glass = system.net.listen_once(q[ids,j:j+1],state,rgb,system.fixed,
                                                      system.command_fixed,system.ink_fixed,None,None,system.params)
                    state = cur.state
                    pick = ids*length+j
                    for one,together in ((cur.context,turn.context),(cur.spelling,turn.spelling)):
                        torch.testing.assert_close(one,together[pick],atol=.0018,rtol=.001)
                    ok = ((r.amount[pick]<.5)&(call[pick]>0)).float()
                    assert torch.equal(state.link,ok)
                    for i,v in enumerate(off):
                        if v in slots:
                            torch.testing.assert_close(glass.point[i],eye.point[slots[v]],atol=.002,rtol=.001)
                for one,together in zip((*state.links,state.page),(*r.links,page)):
                    torch.testing.assert_close(one,together[ids],atol=.0018,rtol=.001)
                net.train()
            print(a,mode,"practice matches online")
        for k,p in net.named_parameters():
            if p.requires_grad:
                assert p.grad is not None and p.grad.isfinite().all() and p.grad.abs().max()>0,k
            else:
                assert p.grad is None,k
        print(a,sizes[-1],"gradient coverage checked")
    assert all(abs(a/b-1.)<.01 for a,b in zip(*sizes))
    if device=="cuda":
        print("Peak MB",round(torch.cuda.max_memory_allocated()/2**20))


if __name__=="__main__":
    from direct_practice import Direct
    ap = argparse.ArgumentParser()
    ap.add_argument("names",nargs="+")
    ap.add_argument("--device",default="cuda")
    ap.add_argument("--source",default="H1R")
    args = ap.parse_args()
    setup(args.device)
    if args.device=="cuda":
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    d = load_json(WORK/"practice.json")
    c = Spoken(d)
    ds = School(d,c,args.device,course=Direct)
    if args.names==["check"]:
        check(ds,c,args.device,args.source)
    else:
        for name in args.names:
            assert name in [a+s for a in "CG" for s in "123"]
            fit(name,c,ds,args.device,args.source)
