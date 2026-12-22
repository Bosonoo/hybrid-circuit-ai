"""SEATING. Separate internal-route supervision from competition without role labels."""
from pathlib import Path
import sys
import itertools
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from sourcebook_learn import task,body,build,training_data,State

BASE={"only":"circuit","all":"circuit","gruonly":"gru","gruall":"gru"}
KINDS=tuple(BASE)
WAYS=torch.tensor(list(itertools.permutations(range(body.ROWS+2),5)))


def loss(y,only):
    # y[n,q,j] is total source probability times correct word mass at source j.
    # The two extra sources are defer and inspect, in that order.
    if only:
        internal=y[:,:3,2:].sum(-1)
        last=y[:,3:].sum(-1)
        return -torch.cat((internal,last),-1).clamp_min(1e-10).log().mean()
    # No grouping. The sum covers all 720 possible assignments.
    selected=y[:,torch.arange(5),WAYS]
    return -selected.prod(-1).sum(-1).clamp_min(1e-30).log().mean()/5.


def objective(net,bundle,only):
    x,counts,q,ordinary=bundle
    b,d=counts.shape[:2]
    z,a=net.sense(x)
    z=z.reshape(b,d,-1)
    a=a.reshape(b,d,body.ROWS+1,body.LIMIT)
    s=net.empty(b,5)
    # The dynamics do not depend on value contents. For training only, propagate
    # five projections onto correct-word indicators in place of full spelling.
    for k in range(d-1):
        s=net.charge(z[:,k],a[:,k],counts[:,k],body.SELF if k==0 else body.OWNER,s)
    shown=torch.bmm(a[:,-1,body.ROWS:],counts[:,-1]).squeeze(1)
    cue=net.sense(q)[0]
    r=net.decide(cue,State(s.volts.repeat_interleave(5,0),s.values)).reshape(b,5,-1)
    path=torch.cat((ordinary.unsqueeze(2),shown.unsqueeze(2),s.values.transpose(1,2)),2)
    return loss(r*path,only)


def fit(kind,seed,steps=task.UPDATES):
    net=build(BASE[kind],seed)
    opt=torch.optim.Adam(net.parameters(),lr=.003,foreach=False)
    gen=np.random.default_rng(task.SEED+seed*2677)
    trace=[]
    chunk=[]
    for u in range(1,steps+1):
        batch=task.batch(gen,"train",task.BATCH,u)
        opt.zero_grad(set_to_none=True)
        loss=objective(net,training_data(batch,None),kind.endswith("only"))
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        chunk.append((float(loss.detach()),float(norm)))
        if u%100==0 or u==steps:
            value,grad=np.mean(chunk,axis=0)
            trace.append(dict(end=u,n=len(chunk),loss=float(value),gradient=float(grad)))
            chunk=[]
    assert all(torch.isfinite(p).all() for p in net.parameters())
    return net.eval(),trace
