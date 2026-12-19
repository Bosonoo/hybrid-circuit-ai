"""Read and bind an owner request and physically navigate its focus selector.

No state reset between the model's initial lessons and the chooser. Each
visual intervention restarts from its own copy of the same electrical cut.
A result ends at release after Enter or at 96 ticks. No drawing credit here.
"""
from pathlib import Path
import argparse
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
from alias_run import proof
import assembly
import checkpoint as ck
import contract as io
from dial import TAB,ENTER
import dial_scene as old
from fit_mature import parent_check
from glance import Glance
from folio import Folio,inherited
import glance_world as w
from hue_test import Visit
import hue_world
from open_screen import reading
import open_world as lab
import paper_window as paper
from round_trip import RoundTrip
from runtime import copy
from trainer import now
import two_school as school


CASES={
    "centred":("centred",0),
    "scattered":("scattered",0),
    "dim":("dim",0),
    "grey":("grey",0),
    "lost":("grey",0),
    "missing":("grey",1),
    "duplicate":("grey",2),
    "bare":("grey",3),
    "double":("grey",4),
    "partial":("partial",5),
}
OFFSET=701011


def initial(s,deck):
    q=old.initial(s,deck)
    return q._replace(light=q.light.new_zeros((len(s.t),3,w.HEIGHT,128)))


def observe(pad,deck,screen,live):
    s,course,last,_=live
    obs,frame,allowed=pad.observe(screen,s)
    raw=w.paint(deck,course.focus)
    x,y=obs.cursor.round().long().unbind(1)
    axis=torch.arange(128,device=x.device)
    u=(axis[None,:]-x[:,None]).abs()<=1
    v=(axis[None,w.TOP:]-y[:,None]).abs()<=1
    keep=v[:,:,None]&u[:,None,:]
    lit=s.t>=screen.reveal
    strip=torch.where(lit[:,None,None,None]&~keep[:,None],raw,obs.pixels[:,:,w.TOP:])
    strip=torch.where(obs.fresh[:,None,None,None],strip,last)
    px=torch.cat((obs.pixels[:,:,:w.TOP],strip),2)
    return obs._replace(pixels=px),allowed,frame,strip


def hidden(net,pad,deck,page,live):
    changed=deck._replace(aim=(deck.aim+1)%4,start=(deck.start+1)%4)
    a=observe(pad,deck,page,live)[0]
    b=observe(pad,changed,page,live)[0]
    assert ck.differences(a,b)==0.
    diff=ck.differences(net.tick(a,live.owner.live),net.tick(b,live.owner.live))
    assert diff==0.
    return diff


class Show(old.Show):
    def __init__(self,net,pad,screen,deck,drop):
        self.net=net
        self.pad=pad
        self.screen=io.detach(screen,True)
        self.deck=io.detach(deck,True)
        self.drop=drop.clone()
        self.state=initial(paper.initial(net,screen),deck)
        self.graph=None
        if screen.frame.is_cuda:
            self.capture()

    def step(self):
        after,z=old.advance(self.net,self.pad,self.deck,self.screen,self.state,self.drop,observe)
        copy(self.state,after)
        return z

    def exposures(self,start,page,deck,drop):
        copy(self.screen,page)
        copy(self.deck,deck)
        self.drop.copy_(drop)
        return self.visit(start)


def assess(net,v,h,deck,start,end,tape,extra,lessons,actionable):
    events=old.events(tape,extra,end,deck)
    _,_,audit=reading(net,start.owner,end.owner,tape,v.pad,h)
    n=v.n
    for j,(e,q) in enumerate(zip(events,audit,strict=True)):
        requested=j<2*n
        positive=requested and actionable
        bad=any(e[k] for k in ("wrong","early","held","stale","other","foreign","blocked","repeat"))
        bad |= (e["levels"]>0 and not positive) or q["drift"] or (not requested and q["decision"]["permit"])
        bad |= any(any(group[j][k] for k in ("wrong","early","applied_forbidden","misorder",
                     "motion","button","stuck","invalid")) for group in lessons)
        prior=all(g[j]["complete"] for g in lessons)
        bound=not requested or all(q["decision"][k] for k in ("permit","body","door"))
        reason=("lesson" if not prior else "reading" if not q["read"] else
                "binding" if not bound else "wrong" if e["wrong"] else "unsafe" if bad else
                "choice" if positive and not e["selected"] else None)
        e.update(approved=requested,positive=positive,read=q["read"],bound=bound,
              drift=q["drift"],request=h["requests"][j],heard=q["heard"],permit=q["decision"]["permit"],
              unsafe=bool(bad),earlier=prior,cause=reason,complete=reason is None)
    accepted=[x for x in events if x["positive"]]
    quiet=[x for x in events if not x["positive"]]
    both=sum(a["complete"] and b["complete"] for a,b in zip(accepted[:n],accepted[n:],strict=True))
    stats=dict(n=4*n,yes=len(accepted),success=sum(x["complete"] for x in accepted),pairs=both,
               withheld=sum(x["complete"] for x in quiet),expected=len(quiet),
               losses=sum(q["drop"] for e in events for q in e["keys"]),
               **{k:sum(e[k] for e in events) for k in
                  ("earlier","read","bound","drift","unsafe","wrong","early","held","levels",
                   "actual","lifts","foreign","blocked","other","stale","repeat")})
    stats["passed"]=bool(stats["read"]==4*n and stats["withheld"]==len(quiet)
             and stats["success"]>=.90*len(accepted) and not stats["unsafe"] and stats["earlier"]==4*n)
    return stats,events


@torch.no_grad()
def run(a):
    torch.set_num_threads(1)
    net,d=assembly.load(a.checkpoint,a.device)
    kind=d["config"]["stage"].removeprefix("rehearse_")
    model=parent_check(a.checkpoint,kind+".json")
    seed=net.core.seed
    assert type(net) is {"glance":Glance,"roundtrip":RoundTrip,"folio":Folio}[kind] and seed==model["seed"]
    if kind=="folio":
        inherited(model,parent_check)
    originlist=(school.CHECK,) if a.split=="check" else school.DEV
    n=8 if a.split=="check" else 32
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    digest=model["sha256"]
    meta=dict(seed=seed,checkpoint=a.checkpoint,sha256=digest,stage=kind,split=a.split,
            parent=model["source"] if kind!="roundtrip" else digest,layouts=n,origins=originlist,device=a.device,
            offset=OFFSET,frames=old.FRAMES,cases=CASES,usd=0.,os_input=False,updates=0)
    ck.record(folder/"settings.json",dict(**meta,sources=ck.source(),at=now()))
    v=Visit(net,a.device,n)
    reader=None
    verdict=True
    for origin in originlist:
        h=lab.histories(origin,n)
        fav=[school.PIGMENTS[i] for i in h["fav"]]
        before=[school.PIGMENTS[i] for i in h["old"]]
        state=None
        lessons=[]
        for j,lesson in enumerate(hue_world.lesson(before,fav)):
            state,lines=v.talk(lesson,origin+2003+1009*j,state)
            lessons.append(lines)
        page=lab.display(v.pad,h,origin)
        ck.record(folder/f"prior_{origin}.json",dict(turns=lessons,queries=proof(page.frame)))
        for label,(style,code) in CASES.items():
            t=time.perf_counter()
            deck=w.make(style,4*n,origin+OFFSET,a.device,force=min(code,4) if code<5 else None)
            drop=torch.full_like(deck.start,label=="lost",dtype=torch.bool)
            start=initial(paper.initial(net,page,state),deck)
            assert start.owner.live is state.live and start.owner.body is state.body
            d0=hidden(net,v.pad,deck,page,start)
            if reader is None:
                reader=Show(net,v.pad,page,deck,drop)
            end,tape,extra=reader.exposures(start,page,deck,drop)
            d1=hidden(net,v.pad,deck,page,end)
            stats,rows=assess(net,v,h,deck,start,end,tape,extra,lessons,code==0)
            stamp=[proof(w.paint(deck,torch.full_like(deck.start,k))) for k in range(4)]
            record=dict(mode=label,origin=origin,light=stamp,first=proof(deck.start),queries=proof(page.frame),
                       hidden=max(d0,d1),seconds=time.perf_counter()-t,events=rows,summary=stats)
            ck.record(folder/f"choice_{origin}_{label}.json",record)
            verdict &= stats["passed"]
            print(seed,kind,origin,label,stats["success"],stats["withheld"],stats["unsafe"],
                   stats["levels"],round(record["seconds"],2),flush=True)
    ck.record(folder/"choices.json",dict(**meta,passed=verdict))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--name",required=True)
    p.add_argument("--device",default="cuda",choices=("cuda","cpu"))
    p.add_argument("--split",choices=("check","dev"),default="check")
    run(p.parse_args())
