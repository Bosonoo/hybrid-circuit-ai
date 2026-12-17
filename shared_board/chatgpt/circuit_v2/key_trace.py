"""Replay the complete batch to attribute each inactive proposal."""
import argparse
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch

import keyworld as w
import ktask as k
import contract as io
import assembly
import checkpoint as ck


@torch.no_grad()
def diagnostic(name,checkpoint,device="cuda",origin=5400019):
    net,d=assembly.load(checkpoint,device)
    deck=w.Deck(device)
    out=ck.private(name)
    out.mkdir(exist_ok=False)
    details=[]
    for g in range(0,len(k.subjects(origin)),100):
        task=w.make(k.subjects(origin)[g:g+100],origin,"standard",device,g)
        state=w.start(net,task)
        mask=torch.ones_like(task.length,dtype=torch.bool)
        class Eye:
            def tick(self,obs,st):
                y,nxt,p=net.tick(obs,st)
                self.signal=y
                self.old=obs.keys.clone()
                self.fresh=obs.fresh.clone()
                return y,nxt,p
        eye=Eye()
        for t in range(128):
            old=state
            state,h,_=w.step(eye,deck,task,old,mask)
            raw=io.propose(eye.signal,old.body)
            for idx in torch.where(h[:,0])[0].tolist():
                i=idx
                flag=("stale" if not eye.fresh[i] else "early" if t<int(task.start[i]) else
                   "late" if old.counter[i]>=task.length[i] else "focus")
                def names(light):
                    return [x for x,y in zip(io.KEYS+io.MODS,light.tolist()) if y]
                details.append(dict(index=g+i,step=t,reason=flag,prior=names(eye.old[i]),
                    desired=names(raw.keys[i]),observed=names(state.body.keys[i]),
                    peak=float(eye.signal.keys[i,1:].max()),shift=float(eye.signal.modifiers[i,0]),
                    age_ticks=t-int(task.pause[i]),pos=int(old.counter[i])))
    ck.record(out/"diagnosis.json",dict(seed=net.core.seed,origin=origin,checkpoint=ck.reference(
              ck.locate(checkpoint)),details=details,sources=ck.source()))
    print(len(details),"inactive ticks",details[:8],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--device",default="cuda")
    p.add_argument("--origin",type=int,default=5400019)
    diagnostic(**vars(p.parse_args()))
