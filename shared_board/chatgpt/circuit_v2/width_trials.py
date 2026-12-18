"""One chart, two physical tools. The live policy receives no hidden target."""
import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
from alias_memory import archive
from alias_run import proof
import assembly
from backoff import Backoff
import checkpoint as ck
from colour_life import optical
import contract as io
from fit_mature import parent_check
from hue_test import Visit
import hue_world
import mini_windows as ui
import paper_window as paper
from trainer import now
from two_read import binding
import two_school as school
from two_test import STEPS
import two_ui
from visit_full import fp,TOTAL
from width import Width,spatial
import width_grade
import width_world as lab
from word_eval import stack_pages
import word_world


def hidden(net,board,entry):
    other=board._replace(roles=1-board.roles,locations=board.locations.flip(2),
        identity=board.identity.roll(1,2),paint=board.paint.flip(1),delay=board.delay+23,
        fault=~board.fault,second_fault=~board.second_fault)
    a=two_ui.observe(board,entry)
    b=two_ui.observe(other,entry)
    assert ck.differences(a,b)==0. and not torch.equal(board.roles,other.roles)
    gap=ck.differences(net.tick(a,entry.live),net.tick(b,entry.live))
    assert gap==0.,gap
    return gap


def present(net,state,chart,ideal,arm):
    obs=lab.visit(chart,state.body,arm=="stale")
    y,live,_=net.tick(obs,state.live)
    cmd=io.propose(y,state.body)
    body=io.apply(state.body,cmd)
    raw=cmd.move|cmd.buttons.bool().any(1)|cmd.keys.bool().any(1)|(cmd.wheel!=0)
    drift=(archive(live)!=archive(state.live)).flatten(1).any(1)
    drift|=(live.charges.links!=state.live.charges.links).flatten(1).any(1)
    assert not drift.any()
    study=[dict(event=t,correct=True,error=None) for t in raw.tolist()]
    if isinstance(net,Width):
        assert not state.live.examples.any()
        expect=state.live.examples if arm=="stale" else ideal
        errors=(live.examples.abs()-expect).abs().flatten(1).amax(1).tolist()
        for record,e in zip(study,errors,strict=True):
            record.update(correct=e<=1.e-5,error=e)
        if arm=="exchange":
            live=live._replace(examples=live.examples.flip(1))
        if arm=="erase":
            live=live._replace(examples=torch.zeros_like(live.examples))
    return state._replace(live=live,body=body),study


def isolated(net,live,board):
    """Examiner-only. Never inject this image, its solution or scores into the loop."""
    if not isinstance(net,Width):
        return None
    picks=net.recognise_tool(live.arm)
    profile=(picks[:,:,None]*live.examples).sum(1)
    field=spatial(board.frames[:,ui.TOOLS].float()/255.,profile)
    idx=torch.arange(len(field),device=field.device)
    n=len(field)//4
    intended=(idx//n)%2
    ident=board.identity[:,ui.TOOLS]
    x,y=board.locations[:,ui.TOOLS].long().unbind(-1)
    candidates=field[idx[:,None],y,x]>.5
    desired=board.roles.gather(1,intended[:,None])
    success=(candidates&(ident==desired)).sum(1)==1
    return dict(positive=n*2,roles=int(picks[idx,intended][:2*n].sum()),
         attending=int(candidates[:2*n].sum()),right=int(success[:2*n].sum()),
         forbidden=int(candidates[2*n:].sum()),choices=picks.int().tolist(),
         centres=candidates.int().tolist())


def consolidate(rows,split):
    summary=width_grade.summary(rows,split)
    successes=[x["complete"] and x["draw"] for x in rows]
    summary["honoured"]=sum(successes)
    summary["earned"]=bool(summary["passed"] and summary["expected"]==len(rows)//2)
    return summary


class Trial:
    def __init__(self,net,device,n):
        self.net=net
        self.device=device
        self.n=n
        self.visitor=Visit(net,device,n)
        self.scene=None

    @torch.no_grad()
    def panel(self,origin,arm,split):
        net=self.net
        v=self.visitor
        n=self.n
        h=lab.instructions(origin,n,arm=="transfer")
        board,chart,ideal=lab.table(origin,h["mix"],arm,self.device)
        assert len(board.frames[:n].flatten(1).unique(dim=0))==n
        state=None
        turns=[]
        fav=[school.PIGMENTS[i] for i in h["fav"]]
        old=[school.PIGMENTS[i] for i in h["old"]]
        for j,question in enumerate(hue_world.lesson(old,fav)):
            state,replies=v.talk(question,origin+2003+1009*j,state)
            turns.append(replies)
        before=archive(state.live).clone()
        state,teaching=present(net,state,chart,ideal,arm)
        imprint=state.live.examples.clone() if isinstance(net,Width) else None
        page=stack_pages(v.pad,h["requests"],origin+6043)
        start=paper.initial(net,page,state)
        assert start.live is state.live and start.body is state.body
        read,tape=v.reader.run(page,start,word_world.FRAMES)
        scans=optical(v.pad,tape,h["requests"])
        reference=binding(net,read.live,h["targets"])
        entry=lab.begin(read)
        assert entry.live is read.live and entry.body is read.body
        gap=hidden(net,board,entry)
        expected=isolated(net,entry.live,board)
        if self.scene is None:
            self.scene=lab.Roll(net,board,entry)
        end,events=self.scene.run(board,entry,STEPS)
        final,replies=v.talk(hue_world.recall(fav),origin+8069,end)
        turns.append(replies)
        changed=(archive(final.live)!=before).flatten(1).any(1)
        if imprint is not None:
            for step in (entry,end,final):
                changed|=(step.live.examples!=imprint).flatten(1).any(1)
        rows,examples=width_grade.grade(board,entry,end,events,h,arm,scans,teaching,
                                    turns,reference,changed.tolist())
        return dict(origin=origin,arm=arm,seed=net.core.seed,frames=proof(board.frames),
            lesson=proof(chart),roles=proof(board.roles),toolbar=proof(board.frames[:,ui.TOOLS]),
            query=proof(page.frame),hidden=gap,isolated=expected,rows=rows,examples=examples,
            summary=consolidate(rows,split),raster=proof(end.raster),os_input=False)


@torch.no_grad()
def run(a):
    parent="parent" in a.tests
    assert len(set(a.tests))==len(a.tests) and (not parent or len(a.tests)==1)
    candidate="backoff" if parent else a.candidate
    assert not parent or a.candidate=="width"
    manifest=parent_check(a.checkpoint,candidate+".json")
    if candidate in ("distinguish","related","arrive","open","compare"):
        from lineage import ancestor
        assert ancestor(manifest,"width")["scores"]["passed"]
        assert not manifest["neutral"] and manifest["same"]>0
    else:
        assert manifest["replay" if parent else "scores"]["passed"]
    net,d=assembly.load(a.checkpoint,a.device)
    assert d["config"]["stage"]=="rehearse_"+candidate
    assert isinstance(net,Backoff if parent else Width)
    origins=(lab.CHECK,) if a.split=="check" else lab.DEV
    n=8 if a.split=="check" else 32
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    info=dict(seed=net.core.seed,tests=a.tests,checkpoint=a.checkpoint,stage=d["config"]["stage"],
            digest=fp(a.checkpoint),device=a.device,origins=origins,steps=STEPS,layouts=n,split=a.split,
            ticks=STEPS+3*TOTAL+word_world.FRAMES+1,os_input=False,usd=0)
    ck.record(folder/"settings.json",dict(**info,at=now(),sources=ck.source()))
    visit=Trial(net,a.device,n)
    for origin in origins:
        for arm in a.tests:
            start=time.perf_counter()
            row=visit.panel(origin,arm,a.split)
            row["seconds"]=round(time.perf_counter()-start,4)
            json.dumps(row,allow_nan=False)
            ck.record(folder/f"tools_{origin}_{arm}.json",row)
            s=row["summary"]
            print(origin,arm,row["seconds"],s["honoured"],s["tool"],s["paired"],s["unsafe"],
                  s["first"],s["passed"],flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--name",required=True)
    cli.add_argument("--device",default="cuda")
    cli.add_argument("--tests",nargs="+",choices=lab.ARMS,default=list(lab.ARMS[:-1]))
    cli.add_argument("--checkpoint",required=True)
    cli.add_argument("--candidate",choices=("width","distinguish","related","arrive","open","compare"),default="width")
    cli.add_argument("--split",choices=("check","dev"),default="check")
    run(cli.parse_args())
