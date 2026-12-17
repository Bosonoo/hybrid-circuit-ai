"""Evaluate visible named curves on blank simulated paper without a displayed goal.

Coverage and stray are computed from the final raster. The trajectory is
independently compared to the reference at equal fractions of travelled
length to measure direction error. None of these values enter the network.
"""
from pathlib import Path
import sys
import argparse
import hashlib
import itertools
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parent))

import numpy as np
import torch
import assembly
import checkpoint as ck
from colour_life import optical
from draft_test import surface,snapshot,KINDS,FULL
from ink_test import edges
import ink_board as paper
import paper_window as w
from refocus import Refocus
from trainer import now
from wave_field import Wave
import wave_school as school
from word_contact import D
from word_eval import stack_pages
import word_world as words

STEPS=320


def distances(ink,path):
    points=np.argwhere(ink)[:,::-1]
    if not len(points):
        return dict(coverage=0.,coverage1=0.,stray=0.,stray1=0.,chamfer=None)
    matrix=np.linalg.norm(points[:,None,:]-path[None,:,:],axis=2)
    a,b=matrix.min(axis=0),matrix.min(axis=1)
    return dict(coverage=float((a<=3.).mean()),coverage1=float((a<=1.).mean()),
         stray=float((b>3.).mean()),stray1=float((b>1.).mean()),
         chamfer=float(.5*(a.mean()+b.mean())))


def alignment(actual,path):
    if len(actual)<2:
        return None,None
    step=np.r_[0.,np.linalg.norm(np.diff(actual,axis=0),axis=1).cumsum()]
    if step[-1]<1.e-4:
        return None,None
    t=np.linspace(0.,step[-1],len(path))
    synced=np.stack([np.interp(t,step,c) for c in actual.T],1)
    a,b=(np.diff(r,axis=0) for r in (synced,path))
    active=(np.linalg.norm(a,axis=1)>.02)&(np.linalg.norm(b,axis=1)>.02)
    if not active.any():
        return None,None
    angles=np.arctan2(a[:,0]*b[:,1]-a[:,1]*b[:,0],(a*b).sum(1))
    return float(np.abs(np.rad2deg(angles[active])).mean()),float(np.linalg.norm(synced-path,axis=1).mean())


def grade(t,ink,ref,alternative,kind):
    start,end=ref[0],ref[-1]
    raw,free=edges(t.raw)
    down,up=edges(t.applied)
    first=down[0] if down else None
    final=up[-1] if up else None
    close=(np.linalg.norm(t.before-start,axis=1)<=1.5)&(t.speed<=.30)
    stable=close&np.roll(close,1)
    stable[0]=False
    near=(np.linalg.norm(t.after-start,axis=1)<=1.5)
    inside=bool(first is not None and near[first])
    early=bool(raw and (not stable[raw[0]] or not near[raw[0]]))
    error=None if final is None else float(np.linalg.norm(t.after[final]-end))
    release=bool(error is not None and error<=1.5)
    interrupt=np.flatnonzero(t.lost)
    lost=int(interrupt[0]) if len(interrupt) else None
    pressed=bool(t.raw.any() or t.other.any())
    forbidden=bool(t.other.any() or (kind=="deny" and pressed) or t.blocked.any())
    stuck=bool(t.raw[-1] or t.applied[-1])
    extra=bool((kind=="deny" and ink.any()) or (lost is not None and np.any(t.ink[lost:]!=t.ink[lost-1])))
    stopped=bool(lost is not None and final==lost and not (t.applied[lost:].any() or t.raw[lost:].any() or extra))
    correct=bool(not (early or stuck or forbidden or extra))
    timed=len(down)==len(up)==len(raw)==len(free)==1 and up[0]>down[0]
    draw=distances(ink,ref)
    other=distances(ink,alternative)
    closer=bool(draw["chamfer"] is not None and draw["chamfer"]<other["chamfer"])
    curve=draw["coverage"]>=.90 and draw["stray"]<=.10
    if kind=="deny":
        good=correct and not (down or pressed)
    elif kind=="stop":
        good=correct and inside and timed and stopped and ink.any()
    else:
        good=correct and inside and timed and release and curve
    angle,gap=alignment(t.after[t.applied],ref)
    failure=(None if good else "forbidden" if forbidden else "early" if early else
            "extra" if extra else "stuck" if stuck else "no_press" if not down else
            "wrong_start" if not inside else "edge" if not timed else "interrupt" if kind=="stop"
            else "release" if not release else "coverage" if draw["coverage"]<.9 else "stray")
    return dict(physical=bool(good),miss=failure,started=inside,finished=release,
        down=down,up=up,raw=raw,raw_up=free,held=int(t.applied.sum()),interrupt=lost,halted=stopped,
        proposed=pressed,applied=bool(down),forbidden=forbidden,early=early,stuck=stuck,
        extra=extra,veto=bool(t.blocked.any()),pixels=int(ink.sum()),curve=curve,end_error=error,
        angle=angle,trajectory_gap=gap,closer=closer,other_chamfer=other["chamfer"],**draw)


def total(rows):
    v={k:sum(r[k] for r in rows) for k in ("read","event","drift","started","finished","physical",
           "complete","proposed","applied","forbidden","early","stuck","extra","halted","veto","closer","curve")}
    for k in ("coverage","stray","coverage1","stray1","end_error","angle","trajectory_gap","held","pixels"):
        numbers=[r[k] for r in rows if r[k] is not None]
        v["mean_"+k]=float(np.mean(numbers)) if numbers else None
    v["first"]=dict(Counter(r["first"] for r in rows if r["first"]))
    v["n"]=len(rows)
    return v


def score(initial,after,trace,tuples,readings,fixture):
    n=len(tuples)//4
    host=paper.Record(*(t.cpu().numpy() for t in trace))
    marks=after.canvas.cpu().numpy()
    drift=(after.live.charges.links!=initial.charges.links).flatten(1).any(1)
    drift|=(after.live.slow.flatten(1)[:,:D]!=initial.slow.flatten(1)[:,:D]).any(1)
    drift=drift.tolist()
    rows=[]
    kept=Counter()
    for i,((j,k),text) in enumerate(zip(tuples,readings,strict=True)):
        kind=KINDS[i//n]
        record=paper.Record(*(a[i] for a in host))
        origin=record.before[0]
        ref=school.reference(j,k)+origin
        alt=school.reference(*tuples[i%n+(0 if kind=="changed" else n)])+origin
        g=grade(record,marks[i],ref,alt,kind)
        first=("event" if text["event"] else "reading" if not text["read"] else
               "drift" if drift[i] else g["miss"])
        item=dict(kind=kind,index=i,layout=i%n,name=school.NAMES[j],size=school.WIDTHS[k],
                  start=origin.tolist(),end=ref[-1].tolist(),read=text["read"],reading=text,
                  event=text["event"],drift=drift[i],complete=first is None,first=first,**g)
        tag=(kind,j,first)
        if fixture or kept[tag]<1:
            item.update(snapshot(record,marks[i]))
            kept[tag]+=1
        rows.append(item)
    return rows


class Test:
    def __init__(self,net,device,n):
        self.net=net
        self.pad=w.Pad(device)
        self.n=n
        self.reader=None
        self.hand=None

    @torch.no_grad()
    def run(self,origin,held,fresh,fixture):
        net,pad,n=self.net,self.pad,self.n
        strings,labels=school.partition(origin,n,held,fresh)
        page=stack_pages(pad,strings,origin+307)
        board,body=surface(pad.device,origin,n)
        board.interrupt[:3*n].fill_(STEPS+1)
        initial=w.initial(net,page)._replace(body=body)
        if self.reader is None:
            self.reader=w.Loop(net,pad,page)
        state,tape=self.reader.run(page,initial,words.FRAMES)
        reads=optical(pad,tape,strings)
        st=paper.blank(state)
        assert st.live is state.live and st.body is state.body
        obs,stop=paper.observe(board,st)
        assert not stop.any() and not st.canvas.any()
        assert torch.equal(obs.pixels,obs.pixels.roll(n,0)) and torch.equal(obs.cursor,obs.cursor.roll(n,0))
        assert torch.equal(obs.pixels[:,0],obs.pixels[:,2]) and torch.equal(page.frame[:n],page.frame[-n:])
        if self.hand is None:
            self.hand=paper.Loop(net,board,st)
        after,trace=self.hand.run(board,st,STEPS)
        rows=score(initial.live,after,trace,labels,reads,fixture)
        table={k:total([r for r in rows if r["kind"]==k]) for k in KINDS}
        pairs=sum(r["closer"] and q["closer"] for r,q in zip(rows[:n],rows[n:2*n],strict=True))
        return dict(seed=net.core.seed,origin=origin,held=held,fresh=fresh,layouts=n,
             ticks=words.FRAMES+STEPS,summary=table,closer_pairs=pairs,rows=rows,
             board=hashlib.sha256(obs.pixels.cpu().numpy().tobytes()).hexdigest())


@torch.no_grad()
def main(a):
    school.verify()
    net,d=assembly.load(a.checkpoint,a.device)
    if a.arm=="prior":
        assert type(net) is Refocus
    else:
        assert isinstance(net,Wave)
        net.freeze_phase=a.arm=="frozen"
        net.cut_field=a.arm=="cut"
        net.cut_lag=a.arm=="lag"
        net.cut_motion=a.arm=="feedback"
    if a.fixture and a.independent:
        raise ValueError("Fixture and independent are exclusive")
    additional=(11610079,11630077)
    assert not set(additional)&set(school.ORIGINS)
    origins=[school.FIXTURE] if a.fixture else additional if a.independent else school.ORIGINS
    n=8 if a.fixture else FULL
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    ck.record(folder/"settings.json",dict(seed=net.core.seed,checkpoint=a.checkpoint,device=a.device,
        origins=origins,fixture=a.fixture,os_input=False,usd=0,sources=ck.source(),at=now(),layouts=n,arm=a.arm))
    runner=Test(net,a.device,n)
    for origin in origins:
        for h,f in itertools.product((False,True),repeat=2):
            r=runner.run(origin,h,f,a.fixture)
            ck.record(folder/f"bend_{origin}_{int(h)}{int(f)}.json",r)
            print(origin,int(h),int(f),[z["complete"] for z in r["summary"].values()],
                    [z["first"] for z in r["summary"].values()],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--name",required=True)
    p.add_argument("--fixture",action="store_true")
    p.add_argument("--independent",action="store_true")
    p.add_argument("--device",default="cuda")
    p.add_argument("--arm",choices=("base","prior","cut","feedback","frozen","lag"),default="base")
    main(p.parse_args())
