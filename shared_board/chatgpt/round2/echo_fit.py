"""R1R. Demonstrate full utterances and motion. All earlier supervision stays."""
from pathlib import Path
from functools import partial
import sys
import os
import argparse
import hashlib
if "check" in sys.argv:
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import torch
import torch.nn.functional as F
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from echo_book import Practice
from echo_model import initial,Speaking,ADDED
from reply_fit import (School,combined,fields,addition,old,fit,practice,endpoint,motion,B,
                       OWN,WORK,Q,setup,load_json,Spoken,count,Broader,scale)

STEPS = 10500
BLOCK = ("choice","chat","choice","mix","choice","links","choice","chat","choice","choice")
RATE = .0014


class Repeat(School):
    def __init__(self,d,c,device):
        self.other = Broader(d,c,device)
        self.lesson = Practice(d,c)
        self.table = torch.as_tensor(c.points(),device=device)


def loss(net,mode,b):
    x,rgb,index = fields(mode,b)
    reply = x[:,:,Q:]
    f = partial(combined,spoken=reply[...,0])
    if mode!="choice":
        return old(net,mode,b,f)
    fixed = net.physical()
    t,eye,drive,call,r,aim,all_drive = f(net,x[:,:,:Q],fixed,rgb,index,demonstrate=True)
    gold = reply.flatten(0,1)
    ll = net.logprob(t,gold,fixed)
    nll = -(ll*gold[...,0].ne(0)).sum(1).reshape(B,-1)
    pos,act,v = b[2:]
    hit,move = motion(net,eye,pos,act,v)
    other = all_drive.reshape(B,-1,4)[:,:-1].flatten(0,1)
    quiet = pos[:,None,:1].expand(B,x.shape[1]-1,12,2).flatten(0,1)
    pause = F.softplus(net.hand.step(net.hand.sense(None,other),quiet)[0]).mean()
    # Suppress actual contact on both the blank and the final pointing
    # request. Use the smooth analogue of the three required contact
    # tests (drawing, influence and pen current). Never penalize a
    # particular choice of gate on its own. Q1R has no layout circuit.
    ink = net.ink.paint(aim).reshape(B,x.shape[1],-1,4)[...,3]
    tips = torch.cat((ink[:,:-1,:20].amax(-1),ink[:,-1:,:150].amax(-1)),1)
    contact = call.sigmoid()*(1.-r.amount)*tips.flatten()[:,None].sigmoid()
    reject = -torch.log1p(-.999*contact).mean()
    goal = endpoint(drive,rgb,pos,act)+.66*endpoint(.28*drive,rgb,pos,act)
    return (nll.mean()+1.65*nll[:,-4:].mean()+.60*nll[:,0].mean()+
            .9*hit+8.*move+.95*goal+1.6*pause+2.*reject)


def factors(k):
    if k.startswith("shunt."):
        return 2.8
    if k.startswith("think."):
        return 4.5 if k.endswith((".pair",".logit_g",".rest")) else 1.05
    if k.startswith("command."):
        return 2.7 if k.endswith((".pair",".logit_g",".rest")) else .65
    return .8*scale(k)

@torch.inference_mode()
def equivalence(net,c,b,mode):
    q,rgb,index = fields(mode,b)
    spoken = q[:,:,Q:,0]
    q = q[:,:,:Q]
    agent = Speaking(net,c)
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
        st = x.state._replace(matrix=net.finish(x.state.matrix,drive))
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
        # first utterance, then update only the specified matrices.
        from speak import Stream
        lines = ["Pick a colour for yourself."]*12
        a,_ = agent.observe(lines)
        y,m,next_state = agent.respond(a)
        prev,before = Stream.generate(agent,a)
        assert y==prev and m["finished"]==before["finished"]
        clone,_ = agent.observe(lines)
        agent.generate(clone)
        assert all(torch.equal(s,t) for s,t in zip(clone.state,next_state))
        assert a.state.matrix.data_ptr()!=next_state.matrix.data_ptr()
        assert all(torch.equal(s,t) for k,(s,t) in enumerate(zip(a.state,next_state)) if k!=1)
        silent = agent.respond(a,operation=lambda p:(torch.zeros_like(p[0]),p[1]))[-1]
        assert all(torch.equal(t,v) for t,v in zip(a.state,silent))


def verify(ds,c,device,source):
    for seed in (1,2,3):
        for j in (0,557,920,8530,10798):
            x,view,seen,pos,act,v = ds.lesson.sample(j,seed)
            assert len(x)==B and 8<=x.shape[1]<=16 and x.min()>=0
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
    assert sum(p.numel() for p in net.shunt.parameters())==ADDED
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
    ds = Repeat(d,c,a.device)
    if a.names==["check"]:
        verify(ds,c,a.device,a.source)
    else:
        for name in a.names:
            assert name in [arm+s for arm in "CG" for s in "123"]
            fit(name,c,ds,a.device,a.source,STEPS,"R1Ru" if a.blocked else "R1R",
                partial(initial,blocked=a.blocked),factors,RATE,loss,BLOCK,addition=addition)
