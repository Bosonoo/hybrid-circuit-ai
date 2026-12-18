"""One unbroken printed teaching, dialogue, app, tools, picture and reply."""
from pathlib import Path
import argparse
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import json
import time

import torch
from alias_memory import archive,signals
from alias_run import proof,relevant
from alias_visits import Demonstration,history
import assembly
from assent import Assent
import checkpoint as ck
from colour_life import optical
from desk_test import invisible
import desk_ui as ui
from house import Gallery
from house_grade import evaluate,summary
import house_school as school
from hue_test import Visit
import hue_world as hues
import mini_windows as world
import paper_window as w
from trainer import now
from visit_full import fp,TOTAL
from word_eval import stack_pages
import word_world

STEPS=1100
TICKS=STEPS+3*TOTAL+2*word_world.FRAMES
ARMS=("check","parent","seen","base","fresh","change","mean")


class Tour:
    def __init__(self,net,device,n):
        self.net=net
        self.device=device
        self.n=n
        self.visitor=Visit(net,device,n)
        self.teaching=Demonstration(net,device)
        self.app=None

    @torch.no_grad()
    def panel(self,origin,arm):
        v,net,n=self.visitor,self.net,self.n
        text,labels,names=school.panel(origin,arm)
        h=history(origin,n)
        h["names"]=names
        state,lesson=self.teaching.teach(h,n,1,origin)
        after_lesson=archive(state.live).clone()
        initial=[world.colour.COLOURS[q] for q in h["old"]]
        favourites=[world.colour.COLOURS[q] for q in h["fav"]]
        turns=[]
        for j,message in enumerate(hues.lesson(initial,favourites)):
            state,answers=v.talk(message,origin+2003+1009*j,state)
            turns.append(answers)
        page=stack_pages(v.pad,text,origin+6043)
        assert torch.equal(page.frame[:n],page.frame[n:2*n]) and torch.equal(page.frame[:n],page.frame[3*n:])
        start=w.initial(net,page,state)
        assert start.live is state.live and start.body is state.body
        seen,tape=v.reader.run(page,start,word_world.FRAMES)
        read=optical(v.pad,tape,text)
        go,permit,known=signals(seen.live)[:,:3].unbind(1)
        spectrum=net.predict(seen.live)
        goals=h["original"]
        rgb=torch.from_numpy(world.colour.SWATCH[goals]).to(self.device).float()/255.
        decoded=(spectrum-rgb).norm(dim=1)<=.10
        signals_now=torch.stack((go,permit,known,decoded),1).bool().cpu().tolist()
        display=world.screens(origin+100003,h["stage2"]["mix"],"base")
        assert len(display.frames.flatten(1).unique(dim=0))==n
        board=world.repeated(display,self.device)
        entry=ui.start(seen)
        before=ui.observe(board,entry)
        assert torch.equal(before.pixels[:n],before.pixels[n:2*n])
        assert entry.live is seen.live and entry.body is seen.body
        gap=invisible(net,board,entry)
        if self.app is None:
            self.app=ui.Loop(net,board,entry)
        end,events=self.app.run(board,entry,STEPS)
        final,talk=v.talk(hues.recall(favourites),origin+8069,end)
        turns.append(talk)
        drift=(after_lesson!=archive(final.live)).flatten(1).any(1).cpu().tolist()
        rows,paths=evaluate(board,entry,end,events,labels,goals,lesson,turns,read,signals_now,drift)
        return dict(origin=origin,arm=arm,seed=net.core.seed,n=n,rows=rows,teach=relevant(lesson),
            examples=paths,summary=summary(rows),frame=proof(display.frames),query=proof(page.frame),
            history=proof(after_lesson),marks=proof(end.canvas),hidden_difference=gap,
            os_input=False,ticks=TICKS,steps=STEPS)


@torch.no_grad()
def main(a):
    school.verify()
    net,d=assembly.load(a.checkpoint,a.device)
    if a.arm=="parent":
        assert type(net) is Assent
    else:
        assert isinstance(net,Gallery)
        net.mean_only=a.arm=="mean"
    origins=(school.CHECK,) if a.arm=="check" else school.FRESH if a.arm=="fresh" else school.DEV
    n=8 if a.arm=="check" else 32
    root=ck.private(a.name)
    root.mkdir(exist_ok=False)
    info=dict(seed=net.core.seed,checkpoint=a.checkpoint,digest=fp(a.checkpoint),arm=a.arm,
              n=n,origins=origins,device=a.device,stage=d["config"]["stage"],at=now(),
              os_input=False,usd=0,steps=STEPS,ticks=TICKS,sources=ck.source())
    ck.record(root/"settings.json",info)
    tour=Tour(net,a.device,n)
    for origin in origins:
        begin=time.perf_counter()
        panel=tour.panel(origin,a.arm)
        panel["seconds"]=time.perf_counter()-begin
        json.dumps(panel,allow_nan=False)
        ck.record(root/f"house_{origin}.json",panel)
        print(origin,a.arm,round(panel["seconds"],2),panel["summary"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--name",required=True)
    parser.add_argument("--checkpoint",required=True)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    parser.add_argument("--arm",choices=ARMS,default="base")
    main(parser.parse_args())
