"""WIDECOURSE. No added contacts. Same competition, practice event count and optimisation."""
from pathlib import Path
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import widecourse_cases as task
from sourcebook_learn import build,training_data
from seating_learn import objective

BASE={"names":"circuit","frames":"circuit","rich":"circuit",
      "grunames":"gru","gruframes":"gru","grurich":"gru"}
KINDS=tuple(BASE)
REPLAY=("all","gruall")


def experience(seed,kind,steps):
    random=np.random.default_rng(task.SEED+seed*2677)
    other=np.random.default_rng(task.SALT+239*seed)
    vary=kind.endswith(("names","rich"))
    speak=kind.endswith(("frames","rich"))
    for u in range(1,steps+1):
        paired=task.orig.batch(random,"train",task.BATCH,u)
        yield task.widen(paired,other,vary,speak) if vary or speak else paired


def count(batch):
    # Openings, corrections and delays. The displayed option and all five questions
    # are considered for the practice loss, even when evidence is not selected.
    lines=[s for r in batch for s in (*r.history,r.shown,*r.questions)]
    sizes=[len(task.words(s)) for s in lines]
    assert max(sizes)<=16
    return len(lines),sum(sizes)


def fit(kind,seed,steps=task.UPDATES):
    net=build(BASE[kind],seed)
    opt=torch.optim.Adam(net.parameters(),lr=.003,foreach=False)
    trace=[]
    chunk=[]
    for u,batch in enumerate(experience(seed,kind,steps),1):
        opt.zero_grad(set_to_none=True)
        bundle=training_data(batch,None)
        loss=objective(net,bundle,False)
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        # Final sensory channel is one exactly at an observed word.
        panels=len(bundle[0])+len(bundle[2])
        nwords=int(bundle[0][...,-1].sum()+bundle[2][...,-1].sum())
        chunk.append((float(loss.detach()),float(norm),panels,nwords))
        if u%100==0 or u==steps:
            loss,grad,p,n=np.sum(chunk,axis=0)
            trace.append(dict(end=u,n=len(chunk),loss=loss/len(chunk),gradient=grad/len(chunk),
                      panels=int(p),tokens=int(n)))
            chunk=[]
    assert all(torch.isfinite(p).all() for p in net.parameters())
    return net.eval(),trace


def recount(kind,seed):
    assert kind in REPLAY
    measurements=np.array([count(batch) for batch in experience(seed,kind,task.UPDATES)])
    return list(map(int,measurements.sum(0)))
