"""SOURCEBOOKR. The only new mechanism is a training loss for concurrent recall."""
from pathlib import Path
import sys
import itertools
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from sourcebook_learn import task,body,build,training_data,State

BASE={"split":"circuit","sham":"circuit","grusplit":"gru","grusham":"gru"}
KINDS=tuple(BASE)
ORDER=tuple(torch.tensor(k,dtype=torch.long) for k in zip(*itertools.permutations(range(body.ROWS),3)))


def joint(y,shuffle):
    # y[b,i,j] is the joint probability of reading row j and getting question i right.
    if shuffle is not None:
        rotations=torch.from_numpy(shuffle.random(tuple(y.shape)).argsort(-1)).long()
        y=torch.gather(y,2,rotations)
    a,b,c=ORDER
    return (y[:,0,a]*y[:,1,b]*y[:,2,c]).sum(1)


def objective(net,bundle,shuffle=None):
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
    from_memory=(r[:,:,2:]*s.values.transpose(1,2)).sum(2)
    p=r[:,:,0]*ordinary+r[:,:,1]*shown+from_memory
    assert not ordinary[:,:3].any() and ordinary[:,4].all()
    terms=r[:,:3,2:]*s.values.transpose(1,2)[:,:3]
    mass=joint(terms,shuffle)
    return -(mass.clamp_min(1e-28).log()+p[:,3:].clamp_min(1e-10).log().sum(1)).mean()/5.


def fit(kind,seed,steps=task.UPDATES):
    net=build(BASE[kind],seed)
    opt=torch.optim.Adam(net.parameters(),lr=.003,foreach=False)
    gen=np.random.default_rng(task.SEED+seed*2677)
    order=np.random.default_rng(task.SEED+seed*8153) if kind.endswith("sham") else None
    trace=[]
    chunk=[]
    for u in range(1,steps+1):
        batch=task.batch(gen,"train",task.BATCH,u)
        opt.zero_grad(set_to_none=True)
        loss=objective(net,training_data(batch,None),order)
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
