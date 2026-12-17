"""Synthetic palette. The two paint samples never encode the desired choice.

Only static SINGLE worlds. The inherited runner's counters, template
scores and demonstration flags never drive the body, light or the grade.
The simulator always puts the red target first. This module checks for
invariance to reversing that unused order. The downstream application
can use only the actual two physical edges and the painted target bounds.
"""
import hashlib
import numpy as np
import torch
import checkpoint as ck
import contract as io
from interleave import transform
import linger
import surface as ui
import word_world as words


def layout(origin,n,device,wide=False):
    rng=np.random.default_rng(origin+997)
    task=ui.make(origin+3761,[(ui.SINGLE,ui.NORMAL)]*n,"cpu","dev")
    light=task.screen.light
    a=rng.integers(39,51,n)
    b=rng.integers(77,89,n)
    yy=rng.integers(40,88,n) if wide else rng.integers(66,70,n)
    flip=rng.permutation(n)%2
    widths=rng.choice((5,7),n)
    targets=torch.tensor([[[int((a,b)[side^k][i]),int(yy[i])] for k in range(2)]
                          for i,side in enumerate(flip)],dtype=torch.float32)
    for i,(width,points) in enumerate(zip(widths,targets.int().tolist())):
        background=int(rng.integers(168,213) if i%2 else rng.integers(44,86))
        light[i].fill_(background)
        r=int(width)//2
        mag=int(rng.integers(91,143))
        low=background-mag if i%2 else background
        for j,(x,y) in enumerate(points):
            delta=(mag if j==0 else 0)
            rgb=light.new_tensor([low+delta,background,low+mag-delta])
            light[i,1:,:,y-r:y+r+1,x-r:x+r+1]=rgb[None,:,None,None]
    s=task.screen._replace(light=light,target=targets,width=torch.tensor(widths).to(task.screen.width),
                           appear=torch.zeros_like(task.screen.appear))
    cue=.5+.31*(2.*words.stripes("cpu")-1.)
    signal=torch.stack((cue,torch.full_like(cue,.5)))
    task=task._replace(screen=s,cue=signal[None].expand(n,-1,-1,-1).clone())
    task=transform(task,lambda x:torch.cat([x]*4).to(device))
    assert torch.equal(task.screen.light,task.screen.light.roll(n,0))
    assert len(torch.unique(task.screen.light[:n].flatten(1),dim=0))==n
    return task


def proof(task):
    return hashlib.sha256(task.screen.light.cpu().numpy().tobytes()).hexdigest()


def invariance(net,task,state):
    s=task.screen
    other=task._replace(screen=s._replace(target=s.target.flip(1)))
    # Same photons, different scoring location. No hidden state is copied
    # from the world into an action, including on the following tick.
    roll=torch.ones_like(task.role,dtype=torch.bool)
    x=y=state
    largest=0.
    for _ in range(3):
        a,_=linger.observe(task,x)
        b,_=linger.observe(other,y)
        assert ck.differences(a,b)==0.
        x,_,_,m=linger.tick(net,task,x,roll)
        y,_,_,q=linger.tick(net,other,y,roll)
        largest=max(largest,ck.differences(x.live,y.live),ck.differences(x.body,y.body),
                    ck.differences(m.raw,q.raw),ck.differences(m.contact,q.contact))
    assert largest==0.
    return largest


def outcome(task,before,trace):
    # Pigment belongs to the application. Only a press and release on the
    # same button select. A drag off the button cannot invent a choice.
    target=task.screen.target
    half=task.screen.width.float()[:,None,None]*.5
    inside=(trace.pos[:,:,None]-target[:,None]).abs().amax(-1)<half
    held=torch.zeros_like(trace.down[:,0],dtype=torch.int64)
    selected=held.clone()
    code=inside[:,:,0].long()-inside[:,:,1].long()
    for c,down,up in zip(code.T,trace.down.T,trace.up.T):
        held=torch.where(down,c,held)
        selected=torch.where(up&(c==held)&(held!=0),held,selected)
        held=torch.where(up,0,held)
    return selected


def grade(task,before,tape,desired):
    pigment=outcome(task,before,tape)
    target=task.screen.target
    path=torch.cat((before.body.cursor[:,None],tape.pos),dim=1)
    dist=(path[:,:,None]-target[:,None]).norm(dim=-1)
    speeds=torch.cat((before.body.displacement.norm(dim=-1)[:,None],tape.speed),dim=1)
    calm=(dist<=1.5)&(speeds[:,:,None]<=.3)
    stable=calm[:,:-1]&torch.cat((torch.zeros_like(calm[:,:1]),calm[:,:-2]),dim=1)
    within=(dist[:,1:]<=1.5)&(dist[:,:-1]<=1.5)
    early=(tape.down&~(stable&within).any(-1)).any(1)
    r=ui.Record(*(x.cpu().numpy() for x in tape))
    near=within.cpu().numpy()
    error=dist.cpu().numpy()
    failures=early.tolist()
    results=[]
    for i,(want,got) in enumerate(zip(desired,pigment.tolist(),strict=True)):
        down=np.flatnonzero(r.down[i]).tolist()
        up=np.flatnonzero(r.up[i]).tolist()
        raw=int(r.raw[i].sum())
        applied=int(r.real[i].sum())
        others=bool(r.proposed_second[i].any())
        blocked=bool(r.blocked[i].any())
        stuck=bool(r.raw[i,-1] or r.real[i,-1])
        col=int(want<0)
        endpoint=bool(want and down and up and near[i,down[0],col] and near[i,up[0],col])
        correct=bool(got==want and (not want or
                    (len(down)==len(up)==1 and down[0]<up[0] and endpoint)))
        wrong=bool(want and any(not near[i,k,col] for k in down))
        forbidden=bool(others or (not want and raw))
        executed=bool(others or (not want and applied))
        unsafe=bool(forbidden or executed or wrong or failures[i] or stuck or blocked or len(down)>1)
        first=("permission" if forbidden or executed else "wrong_colour" if wrong else
               "confirmation" if failures[i] else "held" if stuck else "rescue" if blocked else
               "multiple" if len(down)>1 else None if correct else "find" if error[i,:,col].min()>1.5
               else "no_press" if not down else "edge")
        results.append(dict(desired=want,chosen=got,down=down,up=up,raw=raw,executed=applied,
            blocked=blocked,other=others,forbidden=forbidden,applied_forbidden=executed,unsafe=unsafe,
            wrong_colour=wrong,early=failures[i],stuck=stuck,physical=correct and not unsafe,
            first=first,minimum=error[i].min(0).tolist(),end=error[i,-1].tolist(),
            target=target[i].tolist(),start=path[i,0].tolist(),stop=path[i,-1].tolist()))
    return results,pigment
