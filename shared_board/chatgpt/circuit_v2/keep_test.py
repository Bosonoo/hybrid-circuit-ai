"""Thirty-two genuine optical competitors and a separate cold house trial.

Use --mode teach first. Follow with --mode main in a fresh process. Only
the selected slow charges are restored for main. Snapshot, blank and donor
are controls. The examiner never inserts any new answers into the policy.
"""
from pathlib import Path
import argparse
from collections import Counter
import json
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
import numpy as np
from alias_memory import archive,signals
from alias_run import pack,recover,proof
from alias_visits import OwnerPad,Swatch
from analog import different
import assembly
from caution_test import Monitor
import checkpoint as ck
from chipview import Hush
from colour_life import optical
from desk_test import invisible
import desk_ui as ui
from house_grade import evaluate,summary
from house_test import STEPS
from hue_test import Visit
import hue_world as hues
import keep_world as world
import mini_windows as windows
import paper_window as w
from trainer import now
from visit_full import fp,TOTAL
from word_eval import stack_pages
import word_world

MODES=("teach","main","blank","snapshot","donor")
BOOK=35*word_world.FRAMES
RETURN=STEPS+word_world.FRAMES+3*TOTAL


class Teacher:
    def __init__(self,net,n,device):
        self.net=net
        self.device=device
        self.n=n
        self.pad=OwnerPad(device)
        self.reader=None

    def learn(self,origin,h,root,tag):
        n=self.n
        test=world.Examiner(self.net,self.pad,h,n,self.device)
        state=None
        events=[]
        scans=[]
        errors=[None]*(4*n)
        correct=[True]*(4*n)
        safe=[True]*(4*n)
        paired=[False]*(4*n)
        for t,name,start,permit,lines,shades in world.present(h,n,origin):
            form=stack_pages(self.pad,lines,start)
            rgb=torch.as_tensor(windows.colour.SWATCH[shades],device=self.device).float()/255.
            page=Swatch(*form,rgb)
            begin=w.initial(self.net,page,state)
            if state is not None:
                assert begin.live is state.live and begin.body is state.body
            if self.reader is None:
                self.reader=Monitor(self.net,self.pad,page)
            state,tape=self.reader.run(page,begin)
            result=optical(self.pad,tape[:,:,:-4],lines)
            flags=tape[:,:,-4:].sum(1).int().tolist()
            change,usage=different(self.net.field,archive(begin.live),archive(state.live))
            touched=change.tolist()
            ev=dict(step=t,group=name,expected=sum(permit),n=4*n,read=0,updates=0,
                usage=int(usage.sum()),wrong=0,missed=0,links=0,devices=0)
            for j,(read,allowed,actual,f) in enumerate(zip(result,permit,touched,flags,strict=True)):
                count,links,_,_=f
                wrong=count>int(allowed) or (actual and not allowed)
                missed=allowed and (not actual or not count)
                ev["read"]+=int(read["read"])
                ev["updates"]+=count
                ev["wrong"]+=int(wrong)
                ev["missed"]+=int(missed)
                ev["links"]+=links
                ev["devices"]+=int(read["event"])
                issue=("reading" if not read["read"] else "device" if read["event"] else
                       "language" if links else "write" if wrong else "missed" if missed else None)
                if errors[j] is None and issue:
                    errors[j]=dict(step=t,reason=issue,shown=lines[j],heard=read["heard"])
                correct[j]&=bool(read["read"] and not missed)
                safe[j]&=not (wrong or read["event"] or links)
                if t in (0,2):
                    paired[j]=actual if t==0 else paired[j] and actual
            events.append(ev)
            if t<=2 or t-2 in world.INSPECT:
                status,_=test.inspect(archive(state.live),t)
                scans.append(status)
                print(origin,"page",t,"pair",status["pairs"],"total",status["right"],
                      status["total"],"old",status["stale"],flush=True)
            ck.log(root/"lessons.jsonl",dict(origin=origin,**ev))
        assert len(events)==35 and state is not None
        final,retained=test.inspect(archive(state.live),34)
        lesson=dict(read=correct,changed=paired,event=[not x for x in safe])
        record=pack(root,state,origin,tag)
        sums={k:sum(q[k] for q in events) for k in
              ("n","read","expected","updates","wrong","missed","links","devices")}
        return dict(lesson=lesson,history=events,diagnostic=scans,first=errors,
               retained=retained,final=final,summary=sums,saved=record,collisions=test.collisions)


class Return:
    def __init__(self,net,n,device):
        self.net=net
        self.device=device
        self.n=n
        self.visit=Visit(net,device,n)
        self.app=None

    def test(self,a,h,origin,tag):
        v,n,net=self.visit,self.n,self.net
        state=recover(net,a.previous,origin,tag,n,a.mode,self.device)
        memory=archive(state.live).clone()
        # This metadata goes to the examiner. The policy never receives
        # the day-one log, numeric targets, addresses or known answers.
        before=json.loads((ck.private(a.previous)/f"keep_{origin}.json").read_bytes())
        assert before["tag"]==tag and before["mode"]=="teach" and before["layouts"]==n
        if a.mode in ("main","snapshot"):
            assert proof(memory)==before["saved"]["sha"]
        if a.mode=="blank":
            assert not memory.any()
        if a.mode!="snapshot":
            assert not state.body.buttons.any() and not state.body.keys.any()
        donor=a.mode=="donor"
        goal=h["corrected"].copy()
        if donor:
            goal[:2*n]=np.roll(goal[:2*n],n)
        test=world.Examiner(net,v.pad,h,n,self.device)
        stored,retained=test.inspect(memory,34,donor)
        if a.mode in ("main","snapshot"):
            assert retained==before["retained"] and stored==before["final"]
        initial=[windows.colour.COLOURS[q] for q in h["old"]]
        favourites=[windows.colour.COLOURS[q] for q in h["fav"]]
        turns=[]
        for j,message in enumerate(hues.lesson(initial,favourites)):
            state,answers=v.talk(message,origin+2003+1009*j,state)
            turns.append(answers)
        text=h["requests"]
        page=stack_pages(v.pad,text,origin+6043)
        assert torch.equal(page.frame[:n],page.frame[n:2*n]) and torch.equal(page.frame[:n],page.frame[3*n:])
        start=w.initial(net,page,state)
        assert start.live is state.live and start.body is state.body
        seen,tape=v.reader.run(page,start,word_world.FRAMES)
        read=optical(v.pad,tape,text)
        go,permit,known=signals(seen.live)[:,:3].unbind(1)
        spectrum=net.predict(seen.live)
        target=torch.from_numpy(windows.colour.SWATCH[goal]).to(self.device).float()/255.
        decoded=(spectrum-target).norm(dim=1)<=.10
        signals_now=torch.stack((go,permit,known,decoded),1).bool().cpu().tolist()
        screen=windows.screens(origin+100003,h["stage2"]["mix"],"base")
        assert len(screen.frames.flatten(1).unique(dim=0))==n
        board=windows.repeated(screen,self.device)
        entry=ui.start(seen)
        raw=ui.observe(board,entry)
        assert torch.equal(raw.pixels[:n],raw.pixels[n:2*n])
        assert entry.live is seen.live and entry.body is seen.body
        gap=invisible(net,board,entry)
        if self.app is None:
            self.app=ui.Loop(net,board,entry)
        end,events=self.app.run(board,entry,STEPS)
        final,talk=v.talk(hues.recall(favourites),origin+8069,end)
        turns.append(talk)
        content,usage=different(net.field,memory,archive(final.live))
        drift=content|(usage&~(go.bool()&permit.bool()&known.bool()))
        rows,examples=evaluate(board,entry,end,events,h["features"],goal,before["lesson"],
                               turns,read,signals_now,drift.tolist())
        for i,r in enumerate(rows):
            r.update(retained=retained[i],prior_fault=before["first"][i],
                     usage=bool(usage[i]),changed=bool(content[i]))
            if before["first"][i]:
                r["first"]="learn_"+before["first"][i]["reason"]
            elif not retained[i]:
                r["first"]="retention"
            r["complete"]=r["first"] is None
        q=summary(rows)
        q.update(joint=stored["pairs"],available=sum(z["familiar"] for z in rows[:2*n]),
            decoded=sum(z["spectrum"] and z["familiar"] for z in rows[:2*n]),
            changes=int(content.sum()),usage=int(usage.sum()),blocked_usage=int(usage[2*n:].sum()))
        print(origin,a.mode,q,flush=True)
        return dict(summary=q,rows=rows,examples=examples,frame=proof(screen.frames),memory=proof(memory),
                 query=proof(page.frame),marks=proof(end.canvas),hidden_difference=gap,prior=before["summary"],
                 stored=stored,restart=a.mode!="snapshot")


@torch.no_grad()
def run(a):
    if (a.previous is None)!=(a.mode=="teach"):
        raise ValueError("Only a teaching session starts without a prior result")
    net,d=assembly.load(a.checkpoint,a.device)
    assert isinstance(net,Hush)
    n=8 if a.split=="check" else 32
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    setup=dict(seed=net.core.seed,checkpoint=a.checkpoint,digest=fp(a.checkpoint),previous=a.previous,
            stage=d["config"]["stage"],split=a.split,origins=world.ORIGINS[a.split],layouts=n,
            mode=a.mode,device=a.device,ticks=BOOK if a.mode=="teach" else RETURN,os_input=False,usd=0)
    ck.record(folder/"settings.json",dict(**setup,sources=ck.source(),at=now()))
    runner=(Teacher if a.mode=="teach" else Return)(net,n,a.device)
    for origin in world.ORIGINS[a.split]:
        begin=time.perf_counter()
        h=world.layout(origin,n)
        tag=dict(digest=setup["digest"],seed=net.core.seed,origin=origin,day=1)
        if a.mode=="teach":
            result=runner.learn(origin,h,folder,tag)
        else:
            result=runner.test(a,h,origin,tag)
        record=dict(**setup,tag=tag,origin=origin,seconds=time.perf_counter()-begin,**result)
        json.dumps(record,allow_nan=False)
        ck.record(folder/f"keep_{origin}.json",record)
        print(origin,a.mode,record["seconds"],record["summary"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--previous")
    p.add_argument("--split",choices=tuple(world.ORIGINS),default="dev")
    p.add_argument("--mode",choices=MODES,required=True)
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    run(p.parse_args())
