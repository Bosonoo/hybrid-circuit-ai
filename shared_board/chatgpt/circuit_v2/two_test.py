"""One synthetic two-pigment visit through the actual recurrent transition."""
import argparse
import json
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
from alias_memory import archive
from alias_run import proof
from alias_visits import Demonstration
import assembly
import checkpoint as ck
from colour_life import optical
from hue_test import Visit
import hue_world
import paper_window as paper
from trainer import now
from two_grade import grade,results
from two_paint import Two
from two_read import binding,hidden
import two_school as school
import two_ui as app
from visit_full import fp,TOTAL
from word_clock import Cadence
from word_eval import stack_pages
import word_world


STEPS=1350
ARMS=("check","base","fresh","parent","swap","alias","primary_fault","secondary_fault")


def exchange(live):
    a=live.arm
    return live._replace(arm=a._replace(first=a.second,second=a.first))


class VisitPair:
    def __init__(self,net,device,n):
        self.net=net
        self.dev=device
        self.n=n
        self.visitor=Visit(net,device,n)
        self.teaching=Demonstration(net,device)
        self.scene=None

    def introduce(self,origin,h,use):
        outcomes=[dict(ok=True,event=False) for _ in range(self.n*4)]
        state=None
        if use:
            import numpy as np
            for j,(names,inks) in enumerate(zip(h["names"],h["lessons"],strict=True)):
                texts=[f"Please keep this shade as {word}." for word in names]
                state,answers=self.teaching.present(texts,np.tile(inks,4),origin+1007*(j+1),state)
                for i,record in enumerate(outcomes):
                    record["event"]|=bool(answers["event"][i])
                    record["ok"]&=bool(answers["changed"][i] and answers["read"][i]
                         and not record["event"] and answers["links"]==0.)
        return state,outcomes

    @torch.no_grad()
    def enter(self,origin,arm):
        n=self.n
        v=self.visitor
        h=school.panel(origin,n,arm=="alias")
        state,lessons=self.introduce(origin,h,arm=="alias")
        fav=[school.PIGMENTS[i] for i in h["fav"]]
        old=[school.PIGMENTS[i] for i in h["old"]]
        turns=[]
        for j,question in enumerate(hue_world.lesson(old,fav)):
            state,replies=v.talk(question,origin+2003+1009*j,state)
            turns.append(replies)
        before=archive(state.live).clone()
        page=stack_pages(v.pad,h["requests"],origin+6043)
        start=paper.initial(self.net,page,state)
        assert state.live is start.live and state.body is start.body
        read,tape=v.reader.run(page,start,word_world.FRAMES)
        scans=optical(v.pad,tape,h["requests"])
        reference=binding(self.net,read.live,h["targets"])
        if arm=="swap":
            read=read._replace(live=exchange(read.live))
            h["targets"]=[(b,a) for a,b in h["targets"]]
        board=school.world(origin,h,arm,self.dev)
        assert len(board.frames[:n].flatten(1).unique(dim=0))==n
        entry=app.start(read)
        assert entry.live is read.live and entry.body is read.body
        gap=hidden(self.net,board,entry)
        if self.scene is None:
            self.scene=app.Loop(self.net,board,entry)
        return h,board,entry,before,scans,lessons,turns,reference,fav,gap,proof(page.frame)

    @torch.no_grad()
    def panel(self,origin,arm):
        h,board,entry,before,scans,lessons,turns,reference,fav,gap,digest=self.enter(origin,arm)
        end,events=self.scene.run(board,entry,STEPS)
        final,replies=self.visitor.talk(hue_world.recall(fav),origin+8069,end)
        turns.append(replies)
        changed=(archive(final.live)!=before).flatten(1).any(1).cpu().tolist()
        rows,examples=grade(board,entry,end,events,h,arm,scans,lessons,turns,reference,changed)
        return dict(origin=origin,arm=arm,seed=self.net.core.seed,frames=proof(board.frames),
               query=digest,hidden=gap,rows=rows,examples=examples,summary=results(rows),
               raster=proof(end.raster),os_input=False)


@torch.no_grad()
def run(a):
    net,d=assembly.load(a.checkpoint,a.device)
    assert type(net) is Cadence if a.arm=="parent" else isinstance(net,Two)
    origins=(school.CHECK,) if a.arm=="check" else school.FRESH if a.arm=="fresh" else school.DEV
    n=8 if a.arm=="check" else 32
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    info=dict(seed=net.core.seed,arm=a.arm,checkpoint=a.checkpoint,stage=d["config"]["stage"],
            digest=fp(a.checkpoint),device=a.device,origins=origins,steps=STEPS,layouts=n,
            ticks=STEPS+3*TOTAL+word_world.FRAMES*(3 if a.arm=="alias" else 1),
            os_input=False,usd=0)
    ck.record(folder/"settings.json",dict(**info,at=now(),sources=ck.source()))
    tour=VisitPair(net,a.device,n)
    for origin in origins:
        start=time.perf_counter()
        panel=tour.panel(origin,a.arm)
        panel["seconds"]=round(time.perf_counter()-start,4)
        json.dumps(panel,allow_nan=False)
        ck.record(folder/f"two_{origin}.json",panel)
        print(origin,a.arm,panel["seconds"],panel["summary"],flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--name",required=True)
    cli.add_argument("--device",default="cuda")
    cli.add_argument("--arm",choices=ARMS,default="base")
    cli.add_argument("--checkpoint",required=True)
    run(cli.parse_args())
