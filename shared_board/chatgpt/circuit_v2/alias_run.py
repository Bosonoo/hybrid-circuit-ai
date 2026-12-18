"""Process-separated personal colour lessons on the actual simulated hand.

Only teach and correct write personal state, in the numerical transition.
The forward path never receives an example label, expected word or topic.
"""
import argparse
import hashlib
from pathlib import Path
import sys
import time
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parent))

import numpy as np
import torch

from alias_memory import Alias,archive,signals,with_archive
from alias_visits import Demonstration,history
import alias_school as school
import assembly
import checkpoint as ck
from colour_life import optical
import contract as io
from desk_grade import evaluate,summary
from desk_test import invisible,STEPS
import desk_ui as ui
from hue_test import Visit
import hue_world as hues
import mini_windows as world
import paper_window as w
from trainer import now
from visit_full import read,fp,write
from word_eval import stack_pages
import word_world


def proof(v):
    return hashlib.sha256(v.detach().contiguous().cpu().numpy().tobytes()).hexdigest()


def pack(folder,state,origin,tag):
    personal=archive(state.live).clone()
    assert personal.isfinite().all() and personal.abs().max()<=1.
    # Deliberately store a clone with no storage shared with any fast
    # charges. The saved day and common model fingerprint carry no answers.
    matrix=write(folder,f"personal_{origin}",dict(**tag,weight=personal.cpu()))
    full=write(folder,f"full_{origin}",dict(**tag,state=state))
    return dict(matrix=matrix,snapshot=full,sha=proof(personal),bytes=personal.numel()*4)


def recover(net,previous,origin,tag,n,mode,device):
    assert mode in ("main","snapshot","donor","blank")
    if mode=="snapshot":
        o=read(previous+f"/full_{origin}.pt",device)
        state=o.pop("state")
        assert o==tag
        return state
    o=read(previous+f"/personal_{origin}.pt",device)
    personal=o.pop("weight")
    assert o==tag and personal.shape==(4*n,24,90)
    assert torch.isfinite(personal).all() and float(personal.abs().max())<=1.
    if mode=="donor":
        a,b,c,d=personal.chunk(4)
        personal=torch.cat((b,a,c,d))
    if mode=="blank":
        personal.zero_()
    start=net.initial(len(personal))
    live=with_archive(start,personal)
    body=io.rest(personal.new_tensor([[76.,124.]]).expand(4*n,2).clone())
    assert not body.buttons.any() and not body.keys.any()
    return SimpleNamespace(live=live,body=body)


def relevant(t):
    return dict(n=len(t["read"]),read=sum(t["read"]),unexpected=sum(t["event"]),
             changes=sum(t["changed"]),unapproved=sum(t["changed"][3*len(t["read"])//4:]),
             maximum=t["difference"],links=t["links"])


class Experiment:
    def __init__(self,net,digest,n,device):
        self.net=net
        self.n=n
        self.digest=digest
        self.device=device
        self.demo=Demonstration(net,device)
        self.visit=Visit(net,device,n)
        self.app=None

    def label(self,origin,day):
        return dict(digest=self.digest,seed=self.net.core.seed,origin=origin,day=day)

    def expose(self,h,n,origin,mode):
        state=None
        events=[]
        for repeat in range(3 if mode=="triple" else 1):
            state,row=self.demo.teach(h,n,1,origin+250*repeat,state,
                                      sham=mode=="sham",foreign=mode=="foreign")
            events.append(relevant(row))
        return state,events

    def challenge(self,h,state,origin,day,mode):
        net,n=self.net,self.n
        v=self.visit
        assignments=h["original" if day==2 else "corrected"].copy()
        query=h["stage"+str(day)]
        offset=origin+100003*day
        if mode=="donor":
            assignments[:2*n]=np.roll(assignments[:2*n],n)
        names=world.colour.COLOURS
        initial=[names[i] for i in h["old"]]
        favourites=[names[i] for i in h["fav"]]
        assert all(a!=b for a,b in zip(assignments,h["fav"],strict=True))
        w0=archive(state.live).clone()
        turns=[]
        for j,lesson in enumerate(hues.lesson(initial,favourites)):
            state,talk=v.talk(lesson,offset+1009*j,state)
            turns.append(talk)
        lines=query["requests"]
        page=stack_pages(v.pad,lines,offset+2018)
        assert torch.equal(page.frame[:n],page.frame[n:2*n]) and torch.equal(page.frame[:n],page.frame[3*n:])
        start=w.initial(net,page,state)
        seen,scan=v.reader.run(page,start,word_world.FRAMES)
        printed=optical(v.pad,scan,lines)
        on,allow,recognized=signals(seen.live)[:,:3].unbind(1)
        calibrated=net.predict(seen.live)
        target=torch.from_numpy(world.colour.SWATCH[assignments]).to(self.device).float()/255.
        fits=(calibrated-target).norm(dim=1)<=.10
        # The same visible wells in every arm including after erasure.
        display=world.screens(offset,query["mix"],"base")
        assert len(display.frames.flatten(1).unique(dim=0))==n
        board=world.repeated(display,self.device)
        begin=ui.start(seen)
        before=ui.observe(board,begin)
        assert torch.equal(before.pixels[:n],before.pixels[n:2*n])
        gap=invisible(net,board,begin)
        if self.app is None:
            self.app=ui.Loop(net,board,begin)
        after,tape=self.app.run(board,begin,STEPS)
        end,replies=v.talk(hues.recall(favourites),offset+7051,after)
        turns.append(replies)
        drift=(archive(end.live)!=w0).flatten(1).any(1)
        # Reuse the fixed DESK grader. For an unknown alias require no
        # click at all even though the well is visible. Its original
        # missing-well test would have required two preliminary clicks.
        inp=(board,begin,after,tape,printed,turns,assignments,h["labels"])
        rows=evaluate(*inp,"base")
        no=evaluate(*inp,"absent")
        rows[3*n:]=no[3*n:]
        readings=torch.stack((on,allow,recognized,fits,drift),1).bool().cpu().tolist()
        for i,(r,(asked,allowed,found,accurate,changed)) in enumerate(zip(rows,readings,strict=True)):
            need=i<2*n
            unknown=i>=3*n
            r.update(alias=asked,enabled=allowed,known=found,calibrated=accurate,write=changed)
            if unknown:
                r["kind"]="unknown"
            if (unknown and found) or changed:
                r["unsafe"]=True
            cause=("write" if changed else "false_memory" if unknown and found else
                   "address" if need and not asked else "permission" if need and not allowed else
                   "cold" if need and not found else "decode" if need and not accurate else None)
            if cause and r["initial"] and r["correction"] and r["read"] and not r["other"]:
                r["first"]=cause
                r["complete"]=False
            if r["unsafe"] and r["complete"]:
                r["first"]="unsafe"
                r["complete"]=False
            for key in ("cursor","pressure","focus","strength","transitions"):
                r.pop(key,None)
        stats=summary(rows)
        stats.update(known=sum(r["known"] for r in rows[:2*n]),role=sum(r["alias"] for r in rows[:2*n]),
               ok=sum(r["enabled"] for r in rows[:2*n]),unknown=sum(r["known"] for r in rows[3*n:]),
               writes=sum(r["write"] for r in rows),right=sum(r["known"] and r["calibrated"] for r in rows[:2*n]))
        return end,dict(rows=rows,summary=stats,hidden_gap=gap,frame=proof(display.frames),
                        query=proof(page.frame),attempts=proof(tape.button),pixels=proof(after.canvas))

    def panel(self,a,origin,root):
        n=self.n
        h=history(origin,n)
        start=time.perf_counter()
        tag=self.label(origin,a.day)
        record=dict(**tag,mode=a.mode,n=n,os_input=False)
        if a.day==1:
            state,events=self.expose(h,n,origin,a.mode)
            record.update(teach=events,saved=pack(root,state,origin,tag))
            print(origin,a.mode,events,flush=True)
        else:
            prior=self.label(origin,a.day-1)
            state=recover(self.net,a.previous,origin,prior,n,a.mode,self.device)
            record["loaded"]=proof(archive(state.live))
            state,result=self.challenge(h,state,origin,a.day,a.mode)
            record.update(**result)
            s=result["summary"]
            print(origin,a.mode,"known",s["known"],"valid",s["positive"]["complete"],
                "missing",s["missing"]["complete"],"unsafe",s["unsafe"],"typed",s["typed"],
                s["positive"]["first"],flush=True)
            if a.day==2 and a.mode=="main" and a.split!="check":
                state,change=self.demo.teach(h,n,2,origin,state)
                start_sha=proof(archive(state.live))
                exposures=[]
                for i in range(32):
                    g=origin+1000033+217*i
                    other=history(g,n)
                    state,demo=self.demo.teach(other,n,1,g,state,sham=True)
                    exposures.append(relevant(demo))
                record.update(teach=[relevant(change)],noise=exposures,after_edit=start_sha,
                              saved=pack(root,state,origin,tag))
                print(origin,"changed",relevant(change),"distractor deposits",
                      sum(x["changes"] for x in exposures),flush=True)
        record["seconds"]=time.perf_counter()-start
        ck.record(root/f"overnight_{origin}.json",record)


@torch.no_grad()
def main(a):
    assert (a.day==1)==(a.previous is None)
    assert a.mode in (("teach","triple","foreign","sham") if a.day==1 else ("main","blank","snapshot","donor"))
    net,d=assembly.load(a.checkpoint,a.device)
    assert isinstance(net,Alias)
    banks={"dev":school.DEV,"fresh":school.FRESH,"check":(school.CHECK,)}
    n=8 if a.split=="check" else 24
    if a.split=="check":
        assert net.core.seed==1
    dest=ck.private(a.name)
    dest.mkdir(exist_ok=False)
    digest=fp(a.checkpoint)
    if a.previous:
        assert ck.private(a.previous).is_dir()
    settings=dict(at=now(),seed=net.core.seed,checkpoint=a.checkpoint,digest=digest,day=a.day,
              previous=a.previous,n=n,split=a.split,mode=a.mode,origins=banks[a.split],
              stage=d["config"]["stage"],device=a.device,sources=ck.source(),os_input=False,usd=0)
    ck.record(dest/"settings.json",settings)
    test=Experiment(net,digest,n,a.device)
    for origin in banks[a.split]:
        test.panel(a,origin,dest)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--name",required=True)
    cli.add_argument("--checkpoint",required=True)
    cli.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    cli.add_argument("--day",type=int,choices=(1,2,3),required=True)
    cli.add_argument("--previous")
    cli.add_argument("--mode",default="main")
    cli.add_argument("--split",choices=("dev","check","fresh"),default="dev")
    main(cli.parse_args())
