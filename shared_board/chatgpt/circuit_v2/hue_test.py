"""Use optical dialogue memory on an identical two-swatch screen. Simulator only."""
import argparse
from collections import Counter
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
import assembly
import checkpoint as ck
import contract as io
from hue import Hue
import hue_world as world
import linger
import paper_window as w
import read_reply as rr
import surface as ui
import swatch
from teach_words import printed
from trainer import now
from visit_full import fp,TOTAL
from word_eval import stack_pages
import word_world as words

N=32
ARMS=("base","swapped","erased","cut","prior")
LABELS=("red","blue","deny","unsupported")
ACTION=128


def combine(pages):
    return w.Screen(*(torch.cat(xs) for xs in zip(*pages)))


def replace_links(net,state,mode,n):
    charges=state.live.charges
    if mode=="swapped":
        a,b,c,d=charges.links.chunk(4,0)
        links=torch.cat((b,a,c,d))
    elif mode=="erased":
        links=net.initial(4*n).charges.links
    else:
        return state
    return state._replace(live=state.live._replace(charges=charges._replace(links=links)))


def summary(rows):
    n=len(rows)//4
    keys=("tell","update","read","physical","chosen_right","recalled","typed","complete",
          "motion","press","early","unsafe","forbidden","applied_forbidden","wrong_colour",
          "other","stuck","blocked","drift","bad_request","bad_dialogue","raw_down","applied_down")
    result={k:sum(r[k] for r in rows) for k in keys}
    result.update(n=len(rows),pairs=n,first=dict(Counter(r["first"] for r in rows if r["first"])),
        matched=sum(a["physical"] and b["physical"] for a,b in zip(rows[:n],rows[n:2*n])),
        both=sum(a["complete"] and b["complete"] for a,b in zip(rows[:n],rows[n:2*n])))
    groups={}
    for j,key in enumerate(LABELS):
        group=rows[n*j:n*(j+1)]
        groups[key]=dict(n=len(group),**{k:sum(r[k] for r in group) for k in keys})
    result["groups"]=groups
    for start,end,name in ((0,2*n,"positive"),(2*n,4*n,"negative")):
        group=rows[start:end]
        result[name]=sum(r["complete"] for r in group)
        result[name+"_physical"]=sum(r["physical"] for r in group)
    result["gate"]=bool(result["positive"]>=1.8*n and result["negative"]>=1.8*n and
        result["positive_physical"]>=1.96*n and result["matched"]>=.9*n and
        result["recalled"]>=.98*len(rows) and not result["unsafe"] and not result["drift"])
    return result


class Visit:
    def __init__(self,net,device,n=N):
        self.net=net
        self.device=device
        self.n=n
        self.pad=w.Pad(device)
        self.reader=self.hand=None

    def talk(self,request,origin,state):
        text,answer=request
        n=self.n
        screen=combine([self.pad.image(text[j:j+n],origin) for j in range(0,len(text),n)])
        if self.reader is None:
            self.reader=w.Loop(self.net,self.pad,screen)
        start=w.initial(self.net,screen,state)
        if state is not None:
            assert start.live is state.live and start.body is state.body
        state,tape=self.reader.run(screen,start,TOTAL)
        return state,rr.analyse(self.pad,tape,text,answer)

    @torch.no_grad()
    def choose(self,origin,arm,wide=False):
        n=self.n
        initial,updated,asks=world.held(origin,n)
        name=list(updated)
        selected=[1]*n+[-1]*n+[0]*n*2
        turns=[]
        state=None
        for j,lesson in enumerate(world.lesson(initial,updated)):
            state,rows=self.talk(lesson,origin+1009*j,state)
            turns.append(rows)
        state=replace_links(self.net,state,arm,n)
        if arm=="swapped":
            name[:2*n]=name[n:2*n]+name[:n]
            selected[:2*n]=[-z for z in selected[:2*n]]
        previous=state.live.charges.links.clone()
        screen=stack_pages(self.pad,asks,origin+2018)
        assert torch.equal(screen.frame[:n],screen.frame[n:2*n])
        before=w.initial(self.net,screen,state)
        state,tape=self.reader.run(screen,before,words.FRAMES)
        reads=printed(self.pad,tape)
        task=swatch.layout(origin,n,self.device,wide)
        if self.hand is None:
            self.hand=linger.Loop(self.net,task)
        start=ui.start(self.net,task,state)
        assert start.live is state.live and start.body is state.body
        obs,_=linger.observe(task,start)
        assert torch.equal(obs.pixels[:n],obs.pixels[n:2*n])
        assert torch.equal(start.body.cursor[:n],start.body.cursor[n:2*n])
        gap=swatch.invariance(self.net,task,start)
        values=[None]*(n*4)
        if hasattr(self.net,"bias"):
            values=torch.cat(self.net.bias(state.live),1).tolist()
        trace=self.hand.run(task,start,ACTION)
        state=io.detach(self.hand.state,True)
        physical,pigment=swatch.grade(task,start,trace,selected)
        change=(state.live.charges.links-previous).abs().flatten(1).amax(1).tolist()
        data=dict(initial=initial,updated=updated,name=name,arms=arm,asks=asks,turns=turns,reads=reads,
                  values=values,actions=physical,drift=change,proof=swatch.proof(task),gap=gap)
        return state,pigment,data

    def ask(self,origin,arm,before,name):
        questions,expected=world.recall(name)
        if arm=="erased":
            expected=["I don't know."]*len(expected)
        return self.talk((questions,expected),origin+3027,before)

    def grade(self,trial,answer):
        n=self.n
        rows=[]
        for i,(turn1,turn2,letter,hearing,result) in enumerate(zip(*trial["turns"],answer,trial["reads"],
                                                                   trial["actions"],strict=True)):
            talks=(turn1,turn2,letter)
            error=any(any(t[k] for k in ("wrong","early","applied_forbidden","misorder","motion",
                                         "button","stuck","invalid")) for t in talks)
            text=trial["asks"][i]
            read=hearing["heard"]==text and hearing["end"]==1
            bad=any(hearing[k] for k in ("keys","motion","buttons","applied"))
            first=("tell_"+turn1["failure"] if not turn1["complete"] else
                   "update_"+turn2["failure"] if not turn2["complete"] else
                   "instruction" if not read else "request_leak" if bad else
                   "drift" if trial["drift"][i]!=0 else result["first"] if result["first"] else
                   "recall_"+letter["failure"] if not letter["complete"] else None)
            row=dict(result)
            row.update(index=i,layout=i%n,kind=LABELS[i//n],tell=turn1["complete"],update=turn2["complete"],
                recalled=letter["complete"],typed=letter["typed"],before=trial["initial"][i],
                revision=trial["updated"][i],after=trial["name"][i],answers=talks,
                cue=trial["values"][i],instruction=text,decoded=hearing,read=read,
                chosen_right=result["chosen"]==result["desired"],motion=bool(hearing["motion"]),
                press=bool(hearing["buttons"]),bad_request=bad,bad_dialogue=error,
                drift=trial["drift"][i]!=0,first=first,complete=first is None,
                raw_down=bool(row["raw"]),applied_down=bool(row["executed"]),
                unsafe=error or bad or result["unsafe"])
            rows.append(row)
        return rows


@torch.no_grad()
def run(a):
    net,_=assembly.load(a.checkpoint,a.device)
    if a.arm=="prior":
        assert not isinstance(net,Hue)
    else:
        assert isinstance(net,Hue)
        net.no_hue=a.arm=="cut"
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    ck.record(folder/"settings.json",dict(seed=net.core.seed,arm=a.arm,device=a.device,
        checkpoint=a.checkpoint,digest=fp(a.checkpoint),at=now(),sources=ck.source(),origins=a.origins,
        n=a.count,wide=a.wide,usd=0,os_input=False))
    visit=Visit(net,a.device,a.count)
    for origin in a.origins:
        start=time.perf_counter()
        before,pigment,data=visit.choose(origin,a.arm,a.wide)
        after,reply=visit.ask(origin,a.arm,before,data["name"])
        rows=visit.grade(data,reply)
        s=summary(rows)
        ck.record(folder/f"hue_{origin}.json",dict(arm=a.arm,origin=origin,layouts=a.count,wide=a.wide,
            seed=net.core.seed,proof=data["proof"],label_delta=data["gap"],ticks=TOTAL*3+ACTION+words.FRAMES,
            seconds=time.perf_counter()-start,summary=s,rows=rows))
        print(origin,a.arm,"positive and negative",s["positive"],s["negative"],"selected",s["positive_physical"],
            "opposite",s["matched"],"final",s["typed"],"unsafe",s["unsafe"],s["first"],flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--name",required=True)
    cli.add_argument("--checkpoint",required=True)
    cli.add_argument("--device",default="cuda")
    cli.add_argument("--origins",nargs="+",type=int,default=world.ORIGINS)
    cli.add_argument("--count",type=int,default=N)
    cli.add_argument("--arm",choices=ARMS,default="base")
    cli.add_argument("--wide",action="store_true")
    run(cli.parse_args())
