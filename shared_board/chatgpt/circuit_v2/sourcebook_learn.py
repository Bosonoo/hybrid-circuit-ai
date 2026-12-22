"""Train the four-row cell with only answer mass and a defer signal on other tasks."""
from pathlib import Path
from functools import lru_cache
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import sourcebook_cell as body
import sourcebook_cases as task
from sourcebook_cell import State

KINDS=("circuit","gru","shuffle")


@lru_cache(maxsize=5000)
def practice_features(text):
    return body.features(text),body.symbols(text)


def evidence(text,gold):
    x,words=practice_features(text)
    reaches=np.zeros((body.LIMIT,5),np.float32)
    for i,w in enumerate(words):
        for j,target in enumerate(gold):
            reaches[i,j]=float(w==target)
    return x,reaches


def training_data(trials,gen):
    history=[]
    goals=[]
    questions=[]
    for row in trials:
        y=row.target if gen is None else tuple(row.target[k] for k in gen.permutation(5))
        goals.append([not k for k in y])
        history.append([evidence(t,y) for t in (*row.history,row.shown)])
        questions.extend(practice_features(q)[0] for q in row.questions)
    # Cache belongs only to the practice generator. Targets are never an input to the controller.
    m=len(trials)
    vals=[z for trial in history for z in trial]
    a,b=zip(*vals)
    return (torch.from_numpy(np.stack(a)),torch.from_numpy(np.stack(b)).reshape(m,-1,body.LIMIT,5),
           torch.from_numpy(np.stack(questions)),torch.tensor(goals,dtype=torch.float32))


def objective(net,bundle):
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
    return -torch.log(p.clamp_min(1e-10)).mean()


def build(kind,seed):
    assert seed in (1,2,3) and kind in KINDS
    torch.manual_seed(task.SEED+700+seed)
    return body.Cell("gru" if kind=="gru" else "circuit")


def fit(kind,seed,steps=task.UPDATES):
    net=build(kind,seed)
    opt=torch.optim.Adam(net.parameters(),lr=.003,foreach=False)
    gen=np.random.default_rng(task.SEED+seed*2677)
    order=np.random.default_rng(task.SEED+seed*8153) if kind=="shuffle" else None
    trace=[]
    chunk=[]
    for u in range(1,steps+1):
        batch=task.batch(gen,"train",task.BATCH,u)
        opt.zero_grad(set_to_none=True)
        loss=objective(net,training_data(batch,order))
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
