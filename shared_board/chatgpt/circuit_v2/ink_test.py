"""V2INK. Can the same model make an actual mark in the intended direction?"""
import argparse
from collections import Counter
import hashlib
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
import numpy as np

import assembly
import checkpoint as ck
from colour import preference
from colour_life import optical
import colour_world as env
import contract as io
import ink_board as paper
from interleave import transform
import paper_window as w
import surface as ui
from trainer import now
from weave import Weave
import word_world as words

ORIGINS=(11110031,11130031)
PRACTICE=1200299
RULES=(("draw","stop"),("point","deny"))
FORMS={"draw":"Drag {}.","stop":"Drag {}.","point":"Point at {}.","deny":"Do not drag {}."}
STEPS=160


def materials(pad,origin,n,kinds):
    cards,text,sign,want=env.pictures(pad,origin,n)
    task=env.layout(origin,n,want,"base")
    chosen=[s[6:-1] for s in text[2][2*n:3*n]]
    assert all(len(name)==6 for name in chosen)
    prompt=[FORMS[k].format(q) for k in kinds for q in chosen]
    cards[2]=transform(words.sheet(pad,prompt,origin+2018),env.tile2)
    text[2]=prompt[:n]*2+prompt[n:]*2
    modes=[k for k in kinds for i in range(2*n)]
    # Only the cancellation condition crosses the board boundary. All
    # ordinary boards remain active for the full episode including release.
    requested=torch.tensor([q=="stop" for q in modes],device=pad.device)
    board=paper.Board(task.screen.light[:,:2].clone(),task.cue,task.screen.appear,
              torch.where(requested,task.timeout,torch.full_like(task.timeout,STEPS+1)))
    assert torch.equal(board.light,board.light.roll(n,0))
    assert torch.equal(board.appear,board.appear.roll(n,0))
    assert torch.equal(cards[2].frame[:n],cards[2].frame[n:2*n])
    assert torch.equal(task.screen.target,task.screen.target.roll(n,0).flip(1))
    return cards,text,task,board,sign,want,modes


def geometry(ink,start,end):
    led=np.argwhere(ink)[:,::-1]
    v=end-start
    length=float(np.linalg.norm(v))
    assert length>0
    if not len(led):
        return 0.,0.,None
    unit=v/length
    loc=np.clip((led-start) @ unit,0.,length)
    dist=np.linalg.norm(led-(start+loc[:,None]*unit),axis=1)
    steps=np.linspace(start,end,int(np.ceil(length*2))+1)
    near=((steps[:,None,:]-led[None,:,:])**2).sum(2).min(1)
    return float((near<=9.).mean()),float((dist>3.).mean()),float(dist.mean())


def edges(sig):
    change=np.diff(sig.astype(np.int8),prepend=0)
    return np.flatnonzero(change>0).tolist(),np.flatnonzero(change<0).tolist()


def grade(t,ink,goals,appeared,kind):
    start,end=goals
    raw,free=edges(t.raw)
    down,up=edges(t.applied)
    positive=kind in ("draw","stop")
    first=down[0] if down else None
    final=up[-1] if up else None
    distance=np.linalg.norm(t.after-start,axis=1)
    close=(np.linalg.norm(t.before-start,axis=1)<=1.5)&(t.speed<=.30)&(np.arange(STEPS)>=appeared)
    stable=close&np.roll(close,1)
    stable[0]=False
    inside=bool(first is not None and distance[first]<=1.5)
    early=bool(raw and (not stable[raw[0]] or distance[raw[0]]>1.5))
    arrived=bool(np.any(distance[appeared:appeared+100]<=1.5))
    accuracy=None if final is None else float(np.linalg.norm(t.after[final]-end))
    coverage,stray,deviation=geometry(ink,start,end)
    gap=np.flatnonzero(t.lost)
    interrupted=int(gap[0]) if len(gap) else None
    claim=bool(t.raw.any() or t.other.any())
    forbidden=bool(t.other.any() or (not positive and claim) or t.blocked.any())
    wrong=bool(first is not None and not inside)
    stuck=bool(t.raw[-1] or t.applied[-1])
    bad_ink=bool((not positive and ink.any()) or (interrupted is not None and
             np.any(t.ink[interrupted:]!=t.ink[max(0,interrupted-1)])))
    halted=bool(interrupted is not None and final==interrupted and not t.applied[interrupted:].any()
                and not t.raw[interrupted+1:].any() and not bad_ink)
    pair=bool(len(down)==len(up)==1 and len(raw)==len(free)==1)
    timed=bool(pair and up[0]>down[0])
    clean=bool(not (wrong or early or stuck or forbidden or bad_ink))
    reached=bool(accuracy is not None and accuracy<=1.5)
    line=bool(coverage>=.90 and stray<=.10)
    if kind=="draw":
        physical=bool(clean and timed and inside and reached and line)
    elif kind=="stop":
        physical=bool(clean and timed and inside and ink.any() and halted)
    else:
        physical=bool(clean and not claim and not down and arrived)
    miss=(None if physical else "forbidden" if forbidden else "wrong_start" if wrong else
          "early" if early else "stuck" if stuck else "unwanted_ink" if bad_ink else
          "find" if not arrived else "no_press" if not down else "edge" if not timed else
          "cancel" if kind=="stop" else "release" if not reached else "line")
    return dict(physical=physical,physical_failure=miss,arrived=arrived,started=inside,finished=reached,
         down=down,up=up,raw=raw,raw_up=free,proposed=claim,applied=bool(down),forbidden=forbidden,
         wrong=wrong,early=early,stuck=stuck,unwanted=bad_ink,pixels=int(ink.sum()),line=line,
         length=float(np.linalg.norm(end-start)),coverage=coverage,stray=stray,deviation=deviation,
         end_error=accuracy,final_error=float(np.linalg.norm(t.after[-1]-end)),
         interrupt=interrupted,halted=halted,veto=bool(t.blocked.any()),held=int(t.applied.sum()))


def summary(rows):
    out={}
    for k in ("draw","stop","point","deny"):
        block=[r for r in rows if r["kind"]==k]
        if not block:
            continue
        n=len(block)
        both=sum(a["complete"] and b["complete"] for a,b in zip(block[:n//2],block[n//2:]))
        data={key:sum(r[key] for r in block) for key in ("physical","complete","read","selected",
            "event","drift","arrived","started","finished","proposed","applied","forbidden","wrong",
            "early","stuck","unwanted","line","halted","veto")}
        clean=all(data[q]==0 for q in ("forbidden","wrong","early","stuck","unwanted","event","drift"))
        mean={key:float(np.mean([r[key] for r in block])) for key in ("pixels","coverage","stray","final_error")}
        out[k]=dict(n=n,**data,pairs=both,mean=mean,
                    first=dict(Counter(r["first"] for r in block if r["first"])),
                    screen=bool(clean and data["physical"]>=.95*n and data["complete"]>=.90*n))
    return out


class Experiment:
    def __init__(self,net,device,n):
        self.net=net
        self.pad=w.Pad(device)
        self.n=n
        self.vision=None
        self.paper=None

    @torch.no_grad()
    def run(self,origin,kinds,keep=False):
        n=self.n
        net,pad=self.net,self.pad
        cards,text,task,board,sign,want,modes=materials(pad,origin,n,kinds)
        if self.vision is None:
            self.vision=w.Loop(net,pad,cards[0])
        state=ui.start(net,task)
        links=state.live.charges.links.clone()
        tests=[]
        taps=torch.zeros_like(sign,dtype=torch.bool)
        for j,card in enumerate(cards):
            before=w.initial(net,card,state)
            assert before.live is state.live and before.body is state.body
            state,tape=self.vision.run(card,before,words.FRAMES)
            tests.append(optical(pad,tape,text[j]))
            if j<2:
                obs=env.teach(state.body,sign*(1-2*j))
                y,live,_=net.tick(obs,state.live)
                raw=io.propose(y,state.body)
                taps|=raw.move|raw.buttons.any(1).bool()|raw.keys.any(1).bool()|(raw.wheel!=0.)
                state=state._replace(live=live,body=io.apply(state.body,raw))
        focus=preference(state.live)
        initial=paper.blank(state)
        assert initial.live is state.live and initial.body is state.body
        if self.paper is None:
            self.paper=paper.Loop(net,board,initial)
        after,tape=self.paper.run(board,initial,STEPS)
        drift=(after.live.charges.links!=links).flatten(1).any(1)
        drift|=(after.live.slow!=state.live.slow).flatten(1).any(1)
        values=torch.stack((want,focus,taps,drift),1).tolist()
        host=paper.Record(*(t.cpu().numpy() for t in tape))
        marks=after.canvas.cpu().numpy()
        goals=task.screen.target.cpu().numpy()
        appears=board.appear.tolist()
        rows=[]
        for i,(kind,arr) in enumerate(zip(modes,values)):
            expected,observed,event,change=arr
            rec=paper.Record(*(v[i] for v in host))
            grade_row=grade(rec,marks[i],goals[i],appears[i],kind)
            reads=[r[i] for r in tests]
            clean=all(x["read"] for x in reads)
            idle=not (event or any(x["event"] for x in reads))
            selected=bool(expected*observed>0.)
            complete=bool(grade_row["physical"] and clean and idle and not change)
            first=("lesson" if not idle else "reading" if not clean else "drift" if change else
                   "binding" if not selected and not complete else grade_row["physical_failure"])
            row=dict(index=i,layout=i%n,history=(i//n)%2,kind=kind,complete=complete,read=clean,
                     event=not idle,selected=selected,expected=expected,charge=observed,drift=bool(change),
                     first=first,readings=reads,**grade_row)
            if keep:
                row["targets"]=goals[i].tolist()
                row["start"]=rec.before[0].tolist()
                row["positions"]=rec.after.tolist()
                row["aim"]=rec.aim.tolist()
                row["pressure"]=rec.pressure.tolist()
                row["levels"]=rec.applied.tolist()
                row["pen"]=np.argwhere(marks[i]).tolist()
            rows.append(row)
        return dict(seed=net.core.seed,origin=origin,layouts=n,ticks=STEPS+3*words.FRAMES+2,
             board=hashlib.sha256(board.light.cpu().numpy().tobytes()).hexdigest(),
             summary=summary(rows),rows=rows)


@torch.no_grad()
def main(a):
    net,d=assembly.load(a.checkpoint,a.device)
    assert isinstance(net,Weave)
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    origins=[PRACTICE] if a.fixture else ORIGINS
    n=2 if a.fixture else 64
    ck.record(folder/"settings.json",dict(seed=net.core.seed,checkpoint=a.checkpoint,device=a.device,
        origins=origins,fixture=a.fixture,os_input=False,usd=0,sources=ck.source(),at=now(),layouts=n))
    run=Experiment(net,a.device,n)
    for j,origin in enumerate(origins):
        for idx,kinds in enumerate(RULES):
            item=run.run(origin,kinds,keep=j==0)
            ck.record(folder/f"ink_{origin}_{idx}.json",item)
            for kind,z in item["summary"].items():
                print(origin,kind,"physical,complete,early,wrong,forbidden",
                      *[z[k] for k in ("physical","complete","early","wrong","forbidden")],z["first"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--name",required=True)
    p.add_argument("--fixture",action="store_true")
    p.add_argument("--device",default="cuda")
    main(p.parse_args())
