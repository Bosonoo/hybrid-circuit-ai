"""Paired short and long approaches with four distinct visible instructions."""
import argparse
from collections import Counter
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))

import numpy as np
import torch
import assembly
import checkpoint as ck
from evaluate import fingerprint
from interleave import transform
import linger
import paper_window as w
from trainer import now
from visit_full import fp
from word_eval import Exam,finish,stack_pages
import word_pairs
import word_world as env


ORIGINS=(11710081,11730089)
N=128
B=32


def place(origin,device):
    task=env.matched(origin,N,device)
    rng=np.random.default_rng(origin+73)
    u=task.screen.target[:N,0].cpu().numpy()
    theta=rng.uniform(0.,2*np.pi,N)
    dist=np.array((1.15,1.3,1.35,1.4,1.425,1.45,1.5,1.65))[(np.arange(N)//2)%8]
    near=u+dist[:,None]*np.stack((np.cos(theta),np.sin(theta)),1)
    corner=np.where(u<64.,rng.uniform(117.,125.,u.shape),rng.uniform(3.,11.,u.shape))
    short=(np.arange(N)%2==0)
    locations=np.where(short[:,None],near,corner)
    cursor=torch.tensor(locations,device=device,dtype=torch.float32).clamp(1.,126.)
    gap=(cursor-task.screen.target[:N,0]).norm(dim=-1)
    assert (gap[1::2]>64.).all() and (gap[::2]<2.).all()
    return task._replace(screen=task.screen._replace(start=cursor.repeat(4,1))),gap.tolist()


class Scope(linger.Loop):
    def run(self,*args,**kwargs):
        self.tape=super().run(*args,**kwargs)
        return self.tape


def metrics(rows):
    s=finish(rows)
    for label in ("near","far"):
        group=[r for r in rows if r["distance_class"]==label]
        z=finish(group)
        for field in ("arrive","brake","first_down","first_motion","switches","release","last_error"):
            values=[r[field] for r in group if r[field] is not None]
            z[field]=[round(float(q),4) for q in np.quantile(values,[.5,.95,1.])] if values else None
        s[label]=z
    s["gate"]=bool(not s["violation"] and not s["touched"] and
              all(s["actions"][k]["score"]["pct"]>=v for k,v in
                  (("point",100.),("single",98.),("double",95.),("drag",95.))))
    return s


def first(a):
    idx=np.flatnonzero(a)
    return int(idx[0]) if len(idx) else None


@torch.no_grad()
def run(a):
    net,_=assembly.load(a.checkpoint,a.device)
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    ck.record(folder/"settings.json",dict(seed=net.core.seed,device=a.device,checkpoint=a.checkpoint,
        digest=fp(a.checkpoint),sources=ck.source(),at=now(),origins=ORIGINS,usd=0,os_input=False))
    requests=word_pairs.exam()
    examiner=Exam(net,a.device)
    for bank,origin in enumerate(ORIGINS):
        task,gap=place(origin,a.device)
        phrases=requests[512+bank*N:512+(bank+1)*N]
        assert len(phrases)==N
        rows=[]
        for start in range(0,N,B):
            block=phrases[start:start+B]
            texts=[line[k] for k in range(4) for line,idx in block]
            part=transform(task,lambda z:z.reshape(4,N,*z.shape[1:])[:,start:start+B].flatten(0,1))
            salt=origin+1009*start
            if examiner.reader is None:
                examiner.reader=w.Loop(net,examiner.pad,stack_pages(examiner.pad,texts,salt))
                examiner.hand=Scope(net,part)
            scored=examiner.run(texts,part,salt)
            t=examiner.hand.tape
            steady=t.steady.cpu().numpy()
            hit=t.hit.cpu().numpy()
            speed=t.speed.cpu().numpy()
            for i,r in enumerate(scored):
                j=start+i%B
                v=speed[i]
                active=(v>.00001)
                onset=r["down"][0] if r["down"] else None
                until=128 if onset is None else onset+1
                switches=int(np.count_nonzero(np.diff(active[:until].astype(int))>0))
                r.update(layout=j,distance_class="near" if j%2==0 else "far",initial_gap=gap[j],
                         arrive=first(hit[i]),brake=first(steady[i]>=2),first_down=onset,
                         first_motion=first(active),switches=switches,release=r["up"][-1] if r["up"] else None,
                         last_error=float(t.distance[i,-1]))
                rows.append(r)
        summary=metrics(rows)
        ck.record(folder/f"approach_{origin}.json",dict(seed=net.core.seed,origin=origin,
             proof=fingerprint(task.screen),n=N,summary=summary,rows=rows))
        print(origin,summary["gate"],summary["complete"],summary["violation"],
              summary["near"]["first_down"],summary["far"]["first_down"],summary["first"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--checkpoint",required=True)
    parser.add_argument("--name",required=True)
    parser.add_argument("--device",default="cuda")
    run(parser.parse_args())
