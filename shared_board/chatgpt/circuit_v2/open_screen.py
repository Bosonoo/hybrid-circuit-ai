"""Measure long instruction perception and simulate the full physical visit."""
from pathlib import Path
import argparse
import json
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
from alias_memory import archive
from alias_run import proof
import assembly
import checkpoint as ck
from colour_life import optical
from fit_mature import parent_check
from fourth_line import Open
import hue_world
import open_world as lab
import paper_window as paper
from trainer import now
from two_read import binding,hidden
from two_test import VisitPair,STEPS
import two_school as school
import two_ui as app
from visit_full import fp,TOTAL


def reading(net,initial,after,tape,pad,h):
    observations=optical(pad,tape,h["requests"])
    intended=binding(net,after.live,h["targets"])
    shift=(archive(after.live)!=archive(initial.live)).flatten(1).any(1)
    charge=(initial.live.charges.links!=after.live.charges.links).flatten(1).any(1)
    n=len(observations)//2
    rows=[]
    for j,(obs,decision) in enumerate(zip(observations,intended,strict=True)):
        ok=obs["read"] and not obs["event"]
        valid=decision["permit"]==(j<n) and (j>=n or (decision["body"] and decision["door"]))
        drift=bool(shift[j].item() or charge[j].item())
        rows.append(dict(id=j,approved=j<n,decision=decision,drift=drift,**obs,
                        complete=ok and valid and not drift))
    return observations,intended,rows


def counts(rows):
    return dict(n=len(rows),legal=len(rows)//2,read=sum(q["read"] for q in rows),
             moved=sum(q["event"] for q in rows),changed=sum(q["drift"] for q in rows),
             launch=sum(q["decision"]["permit"] and q["approved"] for q in rows),
             negative=sum(q["decision"]["permit"] and not q["approved"] for q in rows),
             total=sum(q["complete"] for q in rows))


def isolated(net,folder,origin,device,n,control):
    pad=paper.Pad(device)
    h=lab.histories(origin,n)
    view=lab.display(pad,h,origin)
    start=paper.initial(net,view)
    loop=paper.Loop(net,pad,view)
    end,tape=loop.run(view,start,lab.FRAMES)
    _,_,data=reading(net,start,end,tape,pad,h)
    score=counts(data)
    record=dict(origin=origin,frames=proof(view.frame),control=control,rows=data,summary=score)
    ck.record(folder/("scan_"+control+"_"+str(origin)+".json"),record)
    print(control,score,flush=True)


class Visit(VisitPair):
    @torch.no_grad()
    def enter(self,origin,arm):
        assert arm=="base"
        n=self.n
        v=self.visitor
        h=lab.histories(origin,n)
        state,lessons=self.introduce(origin,h,False)
        fav=[school.PIGMENTS[i] for i in h["fav"]]
        old=[school.PIGMENTS[i] for i in h["old"]]
        turns=[]
        for j,question in enumerate(hue_world.lesson(old,fav)):
            state,replies=v.talk(question,origin+2003+1009*j,state)
            turns.append(replies)
        before=archive(state.live).clone()
        page=lab.display(v.pad,h,origin)
        start=paper.initial(self.net,page,state)
        assert state.live is start.live and state.body is start.body
        read,tape=v.reader.run(page,start,lab.FRAMES)
        scans,reference,self.audit=reading(self.net,start,read,tape,v.pad,h)
        board=school.world(origin,h,arm,self.dev)
        assert len(board.frames[:n].flatten(1).unique(dim=0))==n
        entry=app.start(read)
        assert entry.live is read.live and entry.body is read.body
        gap=hidden(self.net,board,entry)
        if self.scene is None:
            self.scene=app.Loop(self.net,board,entry)
        return h,board,entry,before,scans,lessons,turns,reference,fav,gap,proof(page.frame)


@torch.no_grad()
def run(a):
    net,d=assembly.load(a.checkpoint,a.device)
    stage=d["config"]["stage"].removeprefix("rehearse_")
    from lineage import ancestor
    assert a.task=="visit" or stage=="open"
    parent=ancestor(parent_check(a.checkpoint,stage+".json"),"open")
    assert parent["verified"] and parent["grades"]["shared"]
    assert isinstance(net,Open) and proof(net.syntax)==parent["contact"]
    set_name=a.split
    n=8 if set_name=="check" else 32
    origins=(school.CHECK,) if set_name=="check" else school.DEV
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    info=dict(seed=net.core.seed,checkpoint=a.checkpoint,stage=d["config"]["stage"],
        digest=fp(a.checkpoint),device=a.device,origins=list(origins),split=set_name,
        layouts=n,task=a.task,frames=lab.FRAMES,os_input=False,usd=0,updates=0,
        ticks=lab.FRAMES if a.task=="scan" else STEPS+3*TOTAL+lab.FRAMES)
    ck.record(folder/"settings.json",dict(**info,at=now(),sources=ck.source()))
    if a.task=="scan":
        old,_=assembly.load(parent["checkpoint_parent"],a.device)
        assert parent["source"]==fp(parent["checkpoint_parent"])
        for origin in origins:
            isolated(old,folder,origin,a.device,n,"old")
            # Observation and initial live state held fixed. This copy has
            # only the receptor extension, all new language directions open-circuited.
            net.syntax.zero_()
            net.syntax[:len(old.syntax)].copy_(old.syntax)
            isolated(net,folder,origin,a.device,n,"longer")
            # Reload the immutable candidate. Never adapt on these examples.
            net,d=assembly.load(a.checkpoint,a.device)
            assert proof(net.syntax)==parent["contact"]
            isolated(net,folder,origin,a.device,n,"shared")
        return
    tour=Visit(net,a.device,n)
    for origin in origins:
        start=time.perf_counter()
        result=tour.panel(origin,"base")
        result.update(audit=tour.audit,reading=counts(tour.audit),seconds=round(time.perf_counter()-start,4))
        json.dumps(result,allow_nan=False)
        ck.record(folder/f"opened_{origin}.json",result)
        print(origin,result["reading"],result["summary"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--task",required=True,choices=("scan","visit"))
    p.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    p.add_argument("--split",choices=("check","dev"),default="check")
    run(p.parse_args())
