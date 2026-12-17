"""A visible sentence, a blank sheet and the same physical pen as the dots test.

Only the grader gets an endpoint. No per-request action code is installed on
the blank page. Stroke rasterisation, cursor feedback and the stop veto live
in ink_board. Keep read errors and a circuit's raw unsafe decisions.
"""
import argparse
from collections import Counter
import hashlib
import itertools
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))

import numpy as np
import torch

from affirm import Affirm
import assembly
import checkpoint as ck
from colour_life import optical
import contract as io
from draft import Draft
import draft_school as school
import ink_board as paper
from ink_test import grade,STEPS
import paper_window as w
from trainer import now
from word_contact import unpack,D
from word_eval import stack_pages
import word_world as env

KINDS=("draw","changed","deny","stop")
FULL=64
INDEPENDENT=(11410057,11430067)


def surface(device,origin,n):
    # No direction or length determines a pixel, body coordinate or clock.
    rng=np.random.default_rng(origin)
    points=rng.uniform(43.,84.,(n,2))
    assert len(set(map(tuple,points)))==n
    xy=torch.as_tensor(points,device=device,dtype=torch.float32).repeat(4,1)
    lights=torch.as_tensor(rng.choice([65,98,164,197,231],n),device=device,dtype=torch.uint8)
    light=lights.repeat(4).view(-1,1,1,1,1).expand(-1,2,3,128,128).clone()
    signal=.5+.31*(2.*env.stripes(device)-1.)
    stripe=torch.stack((signal,torch.full_like(signal,.5)))
    cue=stripe[None].expand(4*n,-1,-1,-1).clone()
    start=torch.zeros(len(xy),dtype=torch.long,device=device)
    interrupt=torch.full_like(start,STEPS+1)
    interrupt[3*n:]=7
    return paper.Board(light,cue,start,interrupt),io.rest(xy)


def totals(rows):
    out={}
    for k in KINDS:
        group=[r for r in rows if r["kind"]==k]
        result={f:sum(r[f] for r in group) for f in ("complete","physical","read","event","drift",
             "started","finished","line","proposed","applied","forbidden","veto","wrong","stuck",
             "early","unwanted","halted","match")}
        result["first"]=dict(Counter(r["first"] for r in group if r["first"]))
        result["mean"]={f:float(np.mean([r[f] for r in group])) for f in ("pixels","coverage","stray")}
        out[k]=dict(n=len(group),**result)
    return out


def geometry(xy,tuples):
    delta=np.stack([school.vector(d,k) for d,k in tuples])
    return np.stack((xy,xy+delta),1)


def plans(net,s):
    if not isinstance(net,Draft):
        return [None]*len(s.body.cursor)
    x=unpack(s.live.retina)[0]
    strength,offset,role=net.retina.plan(x)
    return torch.cat((strength,offset,role),1).tolist()


def snapshot(rec,mark):
    return dict(positions=rec.after.tolist(),aim=rec.aim.tolist(),pressure=rec.pressure.tolist(),
                levels=rec.applied.tolist(),pen=np.argwhere(mark).tolist(),
                strength=rec.strength.tolist(),move=rec.move.tolist())


def evaluate(state,after,live,host,readings,positions,targets,plan,fixture):
    n=len(readings)//4
    drift=(after.live.charges.links!=live.charges.links).flatten(1).any(1)
    drift|=(after.live.slow.flatten(1)[:,:D]!=live.slow.flatten(1)[:,:D]).any(1)
    changes=drift.tolist()
    marks=after.canvas.cpu().numpy()
    rows=[]
    kept=Counter()
    for i,reading in enumerate(readings):
        kind=KINDS[i//n]
        rec=paper.Record(*(v[i] for v in host))
        pair=targets[i]
        metrics=grade(rec,marks[i],pair,0,"draw" if kind=="changed" else kind)
        event=reading["event"]
        complete=bool(reading["read"] and not event and not changes[i] and metrics["physical"])
        first=("event" if event else "reading" if not reading["read"] else "drift" if changes[i]
               else metrics["physical_failure"])
        motion=rec.after[-1]-rec.before[0]
        expected=pair[1]-pair[0]
        projection=float(motion@expected/max(.00001,np.linalg.norm(motion)*np.linalg.norm(expected)))
        # A direction-only diagnostic, never a substitute for the full grade.
        match=bool(projection>np.cos(np.pi/8) and np.linalg.norm(motion)>4)
        idx=positions[i]
        r=dict(kind=kind,layout=i%n,index=i,read=reading["read"],event=event,drift=bool(changes[i]),
               complete=complete,first=first,targets=pair.tolist(),plan=plan[i],reading=reading,
               direction=idx[0],size=idx[1],cosine=projection,match=match,**metrics)
        if fixture or i%n<3 or (first and kept[first]<2):
            r.update(snapshot(rec,marks[i]))
            kept[first]+=1
        rows.append(r)
    return rows


class Experiment:
    def __init__(self,net,device,n):
        self.net=net
        self.pad=w.Pad(device)
        self.n=n
        self.vision=None
        self.paper=None

    @torch.no_grad()
    def run(self,origin,held,fresh,fixture=False):
        n,net,pad=self.n,self.net,self.pad
        lines,combos=school.partition(origin,n,held,fresh)
        page=stack_pages(pad,lines,origin+307)
        board,body=surface(pad.device,origin,n)
        initial=w.initial(net,page)._replace(body=body)
        if self.vision is None:
            self.vision=w.Loop(net,pad,page)
        state,tape=self.vision.run(page,initial,env.FRAMES)
        readings=optical(pad,tape,lines)
        plan=plans(net,state)
        st=paper.blank(state)
        assert st.body is state.body and st.live is state.live
        obs,lost=paper.observe(board,st)
        assert not lost.any() and not st.canvas.any()
        assert torch.equal(obs.pixels,obs.pixels.roll(n,0)) and torch.equal(obs.pixels[:,0],obs.pixels[:,2])
        assert torch.equal(obs.cursor,obs.cursor.roll(n,0))
        assert torch.equal(page.frame[:n],page.frame[-n:])
        if self.paper is None:
            self.paper=paper.Loop(net,board,st)
        after,trace=self.paper.run(board,st,STEPS)
        host=paper.Record(*(t.cpu().numpy() for t in trace))
        targets=geometry(body.cursor.cpu().numpy(),combos)
        rows=evaluate(state,after,initial.live,host,readings,combos,targets,plan,fixture)
        grouped=totals(rows)
        changed=sum(a["match"] and b["match"] for a,b in zip(rows[:n],rows[n:2*n],strict=True))
        proof=hashlib.sha256(obs.pixels.cpu().numpy().tobytes()).hexdigest()
        return dict(seed=net.core.seed,origin=origin,held=held,fresh=fresh,board=proof,layouts=n,
             ticks=env.FRAMES+STEPS,paired_direction=changed,summary=grouped,rows=rows)


@torch.no_grad()
def main(a):
    school.verify()
    net,d=assembly.load(a.checkpoint,a.device)
    if a.arm=="prior":
        assert type(net) is Affirm
    else:
        assert isinstance(net,Draft)
        net.cut_field=a.arm=="cut"
        net.cut_motion=a.arm=="feedback"
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    if a.fixture and a.independent:
        raise ValueError("The fixture is not the independent test")
    origins=[school.FIXTURE] if a.fixture else INDEPENDENT if a.independent else school.ORIGINS
    assert not set(INDEPENDENT)&set(school.ORIGINS)
    n=4 if a.fixture else FULL
    ck.record(folder/"settings.json",dict(seed=net.core.seed,checkpoint=a.checkpoint,device=a.device,
        origins=origins,fixture=a.fixture,os_input=False,usd=0,sources=ck.source(),at=now(),layouts=n,arm=a.arm))
    runner=Experiment(net,a.device,n)
    for origin in origins:
        for held,fresh in itertools.product((False,True),repeat=2):
            record=runner.run(origin,held,fresh,a.fixture)
            ck.record(folder/f"blank_{origin}_{int(held)}{int(fresh)}.json",record)
            print(origin,int(held),int(fresh),[z["complete"] for z in record["summary"].values()],
                  [z["first"] for z in record["summary"].values()],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--name",required=True)
    p.add_argument("--fixture",action="store_true")
    p.add_argument("--independent",action="store_true")
    p.add_argument("--device",default="cuda")
    p.add_argument("--arm",choices=("base","prior","cut","feedback"),default="base")
    main(p.parse_args())
