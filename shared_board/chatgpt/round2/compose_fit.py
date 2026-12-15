"""Z1. End-to-end task loss on the coupled model. No labelled internal events."""
from pathlib import Path
import argparse
import math
import hashlib
import sys
import time

import torch
import torch.nn.functional as F
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import WORK,load_json,save_json,Q
from project import Spoken
from pulse import count
from compose_model import Joined,open_file,LayoutStream
from compose_book import Connections,B
from route_fit import Games,pages,new_inputs,FIXED
from alias_fit import batch
from social_fit import objective as old,short_stream,feed,multiplier,practice
from direct_fit import motion,endpoint
from train import clock,setup,put
from assemble import digest

STEPS = 11100
BLOCK = ("combine","chat","combine","mix","combine","links",
         "route","combine","chat","combine","mix","route")


class Lessons:
    def __init__(self,d,c,device):
        self.new = Connections(d,c)
        self.earlier = Games(d,c,device)
        self.table = torch.as_tensor(c.points(),device=device)

    def sample(self,mode,j,seed,h):
        if mode=="combine":
            return batch(self.new,self.table,j,seed,h)
        return self.earlier.sample(mode,j+84100,seed,h)


def group(net,q,fixed,frames=None,index=None,hard=False,read=False):
    # Same fast practice pass as route_fit.group, including the hard
    # layout decision and ordering of all writes within a turn.
    n,t = q.shape[:2]
    heard = short_stream(net,q,fixed)
    ids = q[...,0].long()
    wire = net.wires(ids).tanh()
    total = (wire.sum(-2)/ids.ne(0).sum(-1,keepdim=True).clamp_min(1).sqrt()).tanh()
    h = heard.context.reshape(n,t,-1)
    z = net.command(torch.cat((.45*h,total,total),-1))[0].flatten(0,1)
    drive = net.to_hand(z)
    blank = net.hand.sense(None,drive).appearance
    if index is not None:
        pi = net.hand.sense(frames,drive[index]).appearance
        blank = blank.index_copy(0,index,pi)
    context = net.voice(heard.context,z,blank)
    raw = net.original(q.flatten(0,1),context)
    aim,call,earlier,page,choose,layout,draw = pages(net,q,context,raw,hard)
    hidden = heard.context[:,:net.widths[1]]
    if isinstance(net,Joined):
        links = net.receive(wire,q,hidden,heard.spelling)
    else:
        links = net.relations(wire,q,net.pos,hidden)
    voice = torch.where(choose,layout,torch.lerp(earlier,links.voice,links.amount))
    goal = None
    if index is not None:
        final = z[index]+links.amount[index]*(links.signal[index]-z[index])
        drive = net.to_hand(final)
        goal = net.hand.sense(frames,drive)
    turn = heard._replace(context=voice)
    if read:
        mark = torch.where(choose,draw>0,(call>0)&(links.amount<.5))
        return turn,goal,drive,page,links,mark
    return turn,goal,aim,call,links,page


def objective(net,mode,b):
    if mode not in ("combine","route"):
        return old(net,mode,b,group)
    x,rgb,index = new_inputs(b)
    hand,act,velocity = b[2:]
    fixed = net.physical()
    turn,goal,drive,_,_,_ = group(net,x[:,:,:Q],fixed,rgb,index,read=True)
    target = x[:,:,Q:].flatten(0,1)
    logp = net.logprob(turn,target,fixed)
    nll = -(logp*target[...,0].ne(0)).sum(1).reshape(len(x),-1)
    stop,speed = motion(net,goal,hand,act,velocity)
    return (.9*nll.mean()+1.2*nll[:,-2].mean()+.32*nll[:,-1].mean()+
            .47*stop+5.*speed+.72*endpoint(drive,rgb,hand,act))


def scale(k):
    if k.startswith("sel."):
        return 1.35
    if k.startswith(("relations.injection.","relations.control.")):
        return .86 if k.endswith((".pair",".logit_g",".rest")) else .31
    if k.startswith("relations."):
        return multiplier(k)*.75
    if k.startswith(("plastic.","think.")):
        return multiplier(k)*.56
    return multiplier(k)*.32


def lessons_check(ds,c):
    for seed in (1,2,3):
        n,seen = 0,set()
        for i in (0,240,597,1534,2740,3088,4275,7191,9900,10322,10955):
            (x,frame,v,pos,_,_),paths,latest,ask,which = ds.new.draw(i,seed)
            assert len(x)==B and v.all() and (frame.xy%2==1).all()
            h = paths.shape[-1]
            count = x.shape[1]-3*h-2
            seen.add((count,h))
            # Confirm each correction, edge and both targets independently
            # against the actual strings that enter the compiled lessons.
            for j,row in enumerate(x):
                def w(t):
                    return [c.pool[z] for z in t if z]
                last = {}
                for z in row[:count]:
                    reply = w(z[Q:])
                    pet = int("cat's" in reply)
                    assert ("dog's" in reply) != bool(pet)
                    lit = reply[-3]
                    assert lit in w(z[:Q])
                    if pet in last:
                        assert last[pet]!=lit
                    last[pet] = lit
                assert all(last[k]==c.pool[latest[j,k]] for k in range(2))
                def goal(k):
                    return int(np.where(paths[j,:,0]==latest[j,k])[0].item())
                from scenes import COLOURS
                for z in range(3):
                    nodes = [c.pool[it] for it in paths[j,z]]+[COLOURS[z]]
                    for u,v in zip(nodes,nodes[1:]):
                        assert sum(u in w(line[:Q]) and v in w(line[:Q]) for line in row[count:-2])==1
                a,b = goal(ask[j]),goal(which[j])
                assert COLOURS[a] in w(row[-2,Q:]) and np.array_equal(pos[j,-1],frame.xy[j,b])
                n += a!=b
        assert n>B and {h for count,h in seen}=={1,2} and {count for count,h in seen}=={3,4}
    print("Correction, name, paths, independent requests and last pose checked.")


def loader_for(add):
    def load(name,c,device,prefix):
        return open_file(name,c,device,prefix,add=add)
    return load



def check_training(ds,c,device,source,loader,session=LayoutStream,test=objective):
    sizes = []
    for arm in "CG":
        net,prior = practice(arm+"1",c,device,source,loader,FIXED)
        sizes.append((count(net),sum(p.numel() for p in net.parameters())))
        for mode in ("combine","chat","mix","links","route"):
            j = 5800
            h,g = [hashlib.blake2b() for _ in (0,1)]
            b = ds.sample(mode,j,1,h)
            ds.sample(mode,j,1,g)
            assert h.hexdigest()==g.hexdigest()
            loss = test(net,mode,b)
            assert loss.isfinite().all()
            loss.backward()
            with torch.inference_mode():
                system = session(net.eval(),c)
                x,rgb,index = new_inputs(b) if mode in ("route","combine") else feed(mode,b)
                q = x[:,:,:Q]
                t,eye,drive,page,r,mark = group(net,q,system.fixed,rgb,index,True,True)
                n,length = q.shape[:2]
                st = net.start(n)
                slots = torch.arange(n,device=device)
                image = {}
                if index is not None:
                    image = {i:j for j,i in enumerate(index.tolist())}
                empty = q.new_zeros(128*128,3,dtype=torch.float32)
                for j in range(length):
                    row = slots*length+j
                    active = [i*length+j for i in range(n)]
                    pixels = None
                    if any(k in image for k in active):
                        pixels = torch.stack([rgb[image[k]] if k in image else empty for k in active])
                    turn,obs = net.listen_once(q[:,j:j+1],st,pixels,system.fixed,system.command_fixed,
                                               system.ink_fixed,None,None,system.params,system.layout)
                    st = turn.state
                    for one,whole in ((turn.context,t.context),(turn.spelling,t.spelling)):
                        torch.testing.assert_close(one,whole[row],atol=.002,rtol=.001)
                    assert torch.equal(st.link.bool(),mark[row])
                    if pixels is not None:
                        key = [k for k in active if k in image]
                        torch.testing.assert_close(obs.point[[k//length for k in key]],
                                                   eye.point[[image[k] for k in key]],atol=.01,rtol=.001)
                for one,whole in zip((*st.links,st.page,st.voltage,st.matrix),
                                     (*r.links,page,t.state.voltage,t.state.matrix)):
                    torch.testing.assert_close(one,whole,atol=.003,rtol=.001)
                net.train()
            print(arm,mode,"equivalent online")
        for k,p in net.named_parameters():
            if p.requires_grad:
                assert p.grad is not None and p.grad.isfinite().all() and p.grad.abs().max()>0,k
            else:
                assert p.grad is None,k
        print(arm,sizes[-1],"gradient coverage checked")
    assert all(abs(a/b-1.)<.01 for a,b in zip(*sizes))
    if device=="cuda":
        print("Peak MB",round(torch.cuda.max_memory_allocated()/2**20))



def fit(name,c,ds,device,source,add,updates=STEPS,prefix="Z1",factors=scale,rate=.0013,
        objective_fn=objective,block=BLOCK,frozen=FIXED,loader_override=None):
    loader = loader_override or loader_for(add)
    seed = int(name[1])
    stem = prefix+"_"+name
    if (WORK/f"{stem}.pt").exists():
        print(stem,"already present")
        return
    net,prior = practice(name,c,device,source,loader,frozen)
    meta = dict(started=clock(),name=name,previous=source,parent=prior["practice"],
                total=sum(v.numel() for v in net.parameters()),trainable=count(net),
                state=sum(v.numel() for v in net.start(1)),model_parent=digest(torch.load(
                    WORK/f"{source}_{name}.pt",map_location="cpu",weights_only=True)["model"]),
                connected=add,
                updates=0,milestones=[])
    extra = sum(v.numel() for v in net.sel.parameters()) if add else 0
    assert meta["total"]==prior["total"]+extra and meta["state"]==prior["state"]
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



if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names",nargs="+")
    ap.add_argument("--device",default="cuda")
    ap.add_argument("--source",default="Y1R")
    ap.add_argument("--control",action="store_true")
    opt = ap.parse_args()
    setup(opt.device)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    d = load_json(WORK/"practice.json")
    c = Spoken(d)
    ds = Lessons(d,c,opt.device)
    if opt.names==["lessons"]:
        lessons_check(ds,c)
    elif opt.names==["check"]:
        lessons_check(ds,c)
        for add in (False,True):
            check_training(ds,c,opt.device,opt.source,loader_for(add))
    else:
        for name in opt.names:
            assert name in [s+t for s in "CG" for t in "123"]
            fit(name,c,ds,opt.device,opt.source,not opt.control,prefix="Z1u" if opt.control else "Z1")
