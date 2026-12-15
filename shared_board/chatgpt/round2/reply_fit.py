"""R1. Imitation on full replies. Earlier own output is demonstrated only
in training. The live transition receives no target at any point.
"""
from pathlib import Path
from functools import partial
import argparse
import hashlib
import sys

import os

# Permit exact arithmetic checks with deterministic CUDA kernels.
if "check" in sys.argv:
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))

from lessons import WORK,Q,load_json
from project import Spoken
from train import setup
from assemble import digest
from alias_fit import batch
from direct_fit import endpoint,motion
from social_fit import practice,fit,feed
from varied_fit import Broader,loss as old,scale
from reply_book import Demonstrations,B,COLOURS,OWN,USER
from reply_model import initial,Replies
from pulse import count

STEPS = 10800
BLOCK = ("choice","chat","choice","mix","choice","links","choice","chat","choice","mix")
RATE = .00135


class School:
    def __init__(self,d,c,device):
        self.other = Broader(d,c,device)
        self.lesson = Demonstrations(d,c)
        self.table = torch.as_tensor(c.points(),device=device)

    def sample(self,mode,j,seed,h):
        if mode!="choice":
            return self.other.sample(mode,j+34000,seed,h)
        return batch(self.lesson,self.table,j,seed,h)


def combined(net,q,fixed,frames=None,index=None,hard=False,*,spoken,extra=False,demonstrate=False):
    # Same as social_fit.joint, except for the extra causal current at
    # the end of each spoken demonstration. Expose the same drive for
    # the H1R supervision on the last teacher position.
    n,t = q.shape[:2]
    heard = net.demonstration(q,spoken,fixed)
    ids = q[...,0].long()
    x = net.wires(ids).tanh()
    total = (x.sum(-2)/ids.ne(0).sum(-1,keepdim=True).clamp_min(1).sqrt()).tanh()
    h = heard.context.reshape(n,t,-1)
    z = net.command(torch.cat((.45*h,total,total),-1))[0].flatten(0,1)
    drive = net.to_hand(z)
    blank = net.hand.sense(None,drive).appearance
    eye = final = None
    if index is not None:
        glass = net.hand.sense(frames,drive[index])
        blank = blank.index_copy(0,index,glass.appearance)
    speak = net.voice(heard.context,z,blank)
    raw = net.original(q.flatten(0,1),speak)
    aim,call,before,page = net.edit(raw,speak.reshape(n,t,-1),hard=hard)
    r = net.relations(x,q,net.pos,heard.context[:,:net.widths[1]])
    if index is not None:
        final = net.to_hand(z[index]+r.amount[index]*(r.signal[index]-z[index]))
        eye = net.hand.sense(frames,final)
    voice = torch.lerp(before,r.voice,r.amount)
    if demonstrate:
        all_drive = net.to_hand(z+r.amount*(r.signal-z))
        return heard._replace(context=voice),eye,final,call,r,aim,all_drive
    return heard._replace(context=voice),eye,final if extra else aim,call,r,page


def fields(mode,b):
    if mode!="choice":
        return feed(mode,b)
    x,rgb = b[:2]
    index = torch.arange(x.shape[1]-1,len(x)*x.shape[1],x.shape[1],device=x.device)
    return x,rgb,index


def loss(net,mode,b):
    x,rgb,index = fields(mode,b)
    reply = x[:,:,Q:]
    # Incoming codes of the demonstrated speaker tokens. No output class
    # or answer at the current turn can influence that turn's logits.
    f = partial(combined,spoken=reply[...,0])
    if mode!="choice":
        return old(net,mode,b,f)
    fixed = net.physical()
    t,eye,drive,_,_,_ = f(net,x[:,:,:Q],fixed,rgb,index,extra=True)
    gold = reply.flatten(0,1)
    ll = net.logprob(t,gold,fixed)
    nll = -(ll*gold[...,0].ne(0)).sum(1).reshape(B,-1)
    pos,act,v = b[2:]
    hit,move = motion(net,eye,pos,act,v)
    # Extra weight on the last four complete answers. No internal labels.
    return (.85*nll.mean()+.95*nll[:,-4:].mean()+.38*nll[:,0].mean()+
            .48*hit+5.*move+.67*endpoint(drive,rgb,pos,act))


def addition(net,prior,m):
    original = {k:v for k,v in net.state_dict().items() if not k.startswith("shunt.")}
    assert digest(original)==prior["model_hash"]
    added = sum(p.numel() for p in net.shunt.parameters())
    assert m["total"]==prior["total"]+added
    m.update(model_parent=prior["model_hash"],added=added,blocked=net.blocked)


def factors(k):
    if k.startswith("shunt."):
        return 2.3
    if k.startswith("think."):
        return 5. if k.endswith((".pair",".logit_g",".rest")) else 1.22
    if k.startswith("command."):
        return 1.5 if k.endswith((".pair",".logit_g",".rest")) else .39
    return .8*scale(k)


@torch.inference_mode()
def equivalence(net,c,b,mode):
    q,rgb,index = fields(mode,b)
    spoken = q[:,:,Q:,0]
    q = q[:,:,:Q]
    agent = Replies(net,c)
    f = agent.fixed
    n,t = len(q),q.shape[1]
    turn,eye,_,_,links,page = combined(net,q,f,rgb,index,True,spoken=spoken)
    st = net.start(n)
    lookup = {} if index is None else {v:i for i,v in enumerate(index.tolist())}
    empty = st.voltage.new_zeros(128*128,3)
    for j in range(t):
        ix = list(range(j,t*n,t))
        use = [v for v in ix if v in lookup]
        image = (torch.stack([rgb[lookup[v]] if v in lookup else empty for v in ix]) if use else None)
        inp = q[:,j:j+1]
        x,obs = net.listen_once(inp,st,image,f,agent.command_fixed,agent.ink_fixed,None,None,agent.params)
        drive = net.current(inp[:,0,:,0],spoken[:,j],f)
        st = x.state._replace(voltage=net.finish(x.state.voltage,drive))
        for u,v in ((x.context,turn.context[ix]),(x.spelling,turn.spelling[ix]),
                    (x.key,turn.key[:,:,j:j+1]),(x.write,turn.write[:,:,j:j+1])):
            torch.testing.assert_close(u,v,atol=.002,rtol=.002)
        if image is not None:
            torch.testing.assert_close(obs.point[[i//t for i in use]],eye.point[[lookup[i] for i in use]],
                                       atol=.012,rtol=.002)
    for u,v in zip((st.voltage,st.matrix,st.page,*st.links),
                    (turn.state.voltage,turn.state.matrix,page,*links.links)):
        torch.testing.assert_close(u,v,atol=.002,rtol=.002)
    # Future speech cannot alter current or past predictions.
    if mode=="choice":
        cut = t//2
        other = spoken.clone()
        other[:,cut:] = spoken[:,cut:].roll(1,0)
        other[:,cut] = spoken[:,0].roll(B//3,0)
        second = combined(net,q,f,rgb,index,True,spoken=other)[0]
        for u,v in ((turn.context,second.context),(turn.spelling,second.spelling)):
            left = u.reshape(n,t,-1)
            right = v.reshape(n,t,-1)
            assert torch.equal(left[:,:cut+1],right[:,:cut+1])
            assert torch.equal(left,right)==net.blocked
        # With no demonstration, greedy generation must be the inherited
        # first utterance, then update exactly the specified voltage.
        from speak import Stream
        lines = ["Pick a colour for yourself."]*12
        a,_ = agent.observe(lines)
        y,m,next_state = agent.respond(a)
        prev,before = Stream.generate(agent,a)
        assert y==prev and m["finished"]==before["finished"]
        clone,_ = agent.observe(lines)
        agent.generate(clone)
        assert all(torch.equal(s,t) for s,t in zip(clone.state,next_state))
        assert a.state.voltage.data_ptr()!=next_state.voltage.data_ptr()
        assert all(torch.equal(s,t) for s,t in zip(a.state[1:],next_state[1:]))


def verify(ds,c,device,source):
    for seed in (1,2,3):
        for j in (0,557,920,8530,10798):
            x,view,seen,pos,act,v = ds.lesson.sample(j,seed)
            assert len(x)==B and 8<=x.shape[1]<=11 and x.min()>=0
            assert seen.all() and (view.xy%2==1).all()
            for i,word in enumerate(OWN):
                sl = slice(i*B//3,(i+1)*B//3)
                assert np.array_equal(x[sl,:,:Q],x[:B//3,:,:Q])
                assert (x[sl,0,Q:]==c.ids(word,True)).all()
            assert np.array_equal(pos[:,-1],view.goals(np.repeat(np.arange(3),B//3)))
    for blocked in (False,True):
        sizes = []
        for arm in "CG":
            net,m = practice(arm+"1",c,device,source,partial(initial,blocked=blocked))
            total = sum(p.numel() for p in net.parameters())
            sizes.append((total,count(net)))
            addition(net,m,dict(total=total))
            for mode in ("mix","links","chat","choice"):
                h,g = [hashlib.blake2b() for _ in (0,1)]
                b = ds.sample(mode,7402,1,h)
                ds.sample(mode,7402,1,g)
                assert h.digest()==g.digest()
                value = loss(net,mode,b)
                assert value.isfinite()
                value.backward()
                equivalence(net.eval(),c,b,mode)
                net.train()
                print(arm,blocked,mode,"equivalence and gradients checked")
            for k,p in net.named_parameters():
                if p.requires_grad:
                    assert p.grad is not None and p.grad.isfinite().all() and p.grad.abs().max()>0,k
                else:
                    assert p.grad is None,k
            print(arm,blocked,sizes[-1],sum(x.numel() for x in net.shunt.parameters()))
        assert all(abs(a/b-1.)<.01 for a,b in zip(*sizes))
    if device=="cuda":
        print("Peak MB",round(torch.cuda.max_memory_allocated()/2**20))


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names",nargs="+")
    ap.add_argument("--source",default="Q1R")
    ap.add_argument("--device",default="cuda")
    ap.add_argument("--blocked",action="store_true")
    a = ap.parse_args()
    setup(a.device)
    if a.names==["check"]:
        torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    d = load_json(WORK/"practice.json")
    c = Spoken(d)
    ds = School(d,c,a.device)
    if a.names==["check"]:
        verify(ds,c,a.device,a.source)
    else:
        for name in a.names:
            assert name in [arm+s for arm in "CG" for s in "123"]
            fit(name,c,ds,a.device,a.source,STEPS,"R1u" if a.blocked else "R1",
                partial(initial,blocked=a.blocked),factors,RATE,loss,BLOCK,addition=addition)
