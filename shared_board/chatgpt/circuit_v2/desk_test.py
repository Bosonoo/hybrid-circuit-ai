"""From one owner page through the physical launcher, pencil, palette and ink."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import torch

import assembly
import checkpoint as ck
from colour_life import optical
from desk import Desk
from desk_grade import evaluate,summary
import desk_ui as ui
from fine import Fine
from hue_test import Visit,replace_links
import hue_world as hues
import mini_windows as world
import paper_window as w
from trainer import now
from visit_full import fp,TOTAL
from word_eval import stack_pages
import word_world

STEPS=640
TICKS=3*TOTAL+word_world.FRAMES+STEPS


@torch.no_grad()
def invisible(net,board,start):
    # Alter every hidden device field, keeping the actual optical observation.
    other=board._replace(locations=board.locations.flip(2),identity=board.identity.roll(1,2),
                        paint=board.paint.flip(2),delay=board.delay+23,fault=~board.fault)
    a=ui.observe(board,start)
    b=ui.observe(other,start)
    assert ck.differences(a,b)==0.
    assert not torch.equal(board.identity,other.identity)
    gap=ck.differences(net.tick(a,start.live),net.tick(b,start.live))
    assert gap==0.,gap
    return gap


class Run:
    def __init__(self,net,n,device,arm):
        self.net,self.n,self.device,self.arm=net,n,device,arm
        self.v=Visit(net,device,n)
        self.app=None

    @torch.no_grad()
    def panel(self,origin):
        v,n,net,arm=self.v,self.n,self.net,self.arm
        began=time.perf_counter()
        first,last,_,mix=world.colour.deck(origin,n)
        names=world.colour.COLOURS
        told=[names[i] for i in first]
        updated=[names[i] for i in last]
        turns=[]
        state=None
        for j,lesson in enumerate(hues.lesson(told,updated)):
            state,rows=v.talk(lesson,origin+1009*j,state)
            turns.append(rows)
        state=replace_links(net,state,arm,n)
        goal=last.copy()
        if arm=="swapped":
            goal[:2*n]=np.roll(goal[:2*n],n)
        text,labels=world.text(origin,n)
        page=stack_pages(v.pad,text,origin+2018)
        assert torch.equal(page.frame[:n],page.frame[n:2*n])
        before=w.initial(net,page,state)
        assert before.live is state.live and before.body is state.body
        read,tape=v.reader.run(page,before,word_world.FRAMES)
        reads=optical(v.pad,tape,text)
        display=world.screens(origin,mix,arm)
        assert len(display.frames.flatten(1).unique(dim=0))==n
        proof=hashlib.sha256(display.frames.numpy().tobytes()).hexdigest()
        board=world.repeated(display,self.device)
        begin=ui.start(read)
        assert begin.live is read.live and begin.body is read.body
        before=ui.observe(board,begin)
        assert torch.equal(before.pixels[:n],before.pixels[n:2*n])
        gap=invisible(net,board,begin)
        if self.app is None:
            self.app=ui.Loop(net,board,begin)
        after,events=self.app.run(board,begin,STEPS)
        prompts=hues.recall([names[j] for j in goal])
        end,answers=v.talk(prompts,origin+7051,after)
        turns.append(answers)
        rows=evaluate(board,begin,after,events,reads,turns,goal,labels,arm)
        result=summary(rows)
        ended=hashlib.sha256(after.canvas.cpu().numpy().tobytes()).hexdigest()
        return dict(origin=origin,seed=net.core.seed,arm=arm,layouts=n,summary=result,
                 rows=rows,seconds=time.perf_counter()-began,ticks=TICKS,steps=STEPS,proof=proof,
                 digest=ended,hidden_gap=gap,os_input=False)


@torch.no_grad()
def main(a):
    net,d=assembly.load(a.checkpoint,a.device)
    assert type(net) is (Fine if a.arm=="parent" else Desk)
    if isinstance(net,Desk):
        net.scramble=a.arm=="scramble"
    stress=a.arm in ("shift","duplicate","absent","wrong")
    origins=[world.CHECK] if a.arm=="check" else world.STRESS if stress else world.HELD
    n=10 if a.arm=="check" else 40
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    ck.record(folder/"settings.json",dict(seed=net.core.seed,checkpoint=a.checkpoint,digest=fp(a.checkpoint),
       arm=a.arm,device=a.device,origins=origins,n=n,stage=d["config"]["stage"],at=now(),
       sources=ck.source(),os_input=False,usd=0))
    runner=Run(net,n,a.device,a.arm)
    for origin in origins:
        panel=runner.panel(origin)
        json.dumps(panel,allow_nan=False)
        ck.record(folder/f"desk_{origin}.json",panel)
        s=panel["summary"]
        p=s["positive"]
        print(origin,a.arm,[p[k] for k in ("launcher","pencil","palette","painted","complete")],
              "denied",s["deny"]["complete"],"missing",s["missing"]["complete"],"typed",s["typed"],
              "both",s["both"],"unsafe",s["unsafe"],"first",s["first"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--device",default="cuda")
    p.add_argument("--name",required=True)
    p.add_argument("--arm",choices=("base","check","parent","scramble","swapped","absent","duplicate",
                                    "wrong","shift"),default="base")
    main(p.parse_args())
