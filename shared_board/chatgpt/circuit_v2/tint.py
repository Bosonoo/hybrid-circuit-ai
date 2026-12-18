"""Test whether a real four-well click sets the ink for the next pen motion.

The same network and state run from the greeting through the last key.
Only the simulator has a palette, selection history and evaluation geometry.
"""
from pathlib import Path
import argparse
import hashlib
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))

import numpy as np
import torch
import assembly
import checkpoint as ck
from colour_life import optical
import coloured_canvas as paint
import contract as io
from draft_test import surface,snapshot
import gamut_world as world
from gamut_test import effects
from hue_test import ACTION,Visit,combine,replace_links
import hue_world as hues
import ink_board as paper
import linger
import paper_window as w
from postcard import instructions,finish,summary,load,resume,BREAK,BEFORE,ENTIRE
import read_reply as rr
import surface as ui
from swatch import invariance,proof
from teach_words import printed
import tint_world as ui_wells
from trainer import now
from visit_full import fp,write,TOTAL
import wave_school as waves
from wave_test import STEPS,grade
from well import Well
from word_contact import D
from word_eval import stack_pages
import word_world as words

ORIGINS=(12510143,12530149)


class Trial(Visit):
    @torch.no_grad()
    def choose(self,origin,arm):
        n=self.n
        first,last,asks,mix=world.deck(origin,n)
        initial=[world.COLOURS[i] for i in first]
        revision=[world.COLOURS[i] for i in last]
        turns=[]
        state=None
        for j,lesson in enumerate(hues.lesson(initial,revision)):
            state,rows=self.talk(lesson,origin+1009*j,state)
            turns.append(rows)
        state=replace_links(self.net,state,arm,n)
        goal=last.copy()
        if arm=="swapped":
            goal[:2*n]=np.roll(goal[:2*n],n)
        names=[world.COLOURS[i] for i in goal]
        history=state.live.charges.links.clone()
        page=stack_pages(self.pad,asks,origin+2018)
        assert torch.equal(page.frame[:n],page.frame[n:2*n])
        begin=w.initial(self.net,page,state)
        state,tape=self.reader.run(page,begin,words.FRAMES)
        reads=printed(self.pad,tape)
        task,xy,wells,colours,width=ui_wells.panel(origin,mix,self.device)
        if self.hand is None:
            self.hand=linger.Loop(self.net,task)
        start=ui.start(self.net,task,state)
        assert start.live is state.live and start.body is state.body
        obs,_=linger.observe(task,start)
        assert torch.equal(obs.pixels[:n],obs.pixels[n:2*n])
        assert torch.equal(start.body.cursor[:n],start.body.cursor[n:2*n])
        gap=invariance(self.net,task,start)
        cue=self.net.predict(state.live).tolist() if hasattr(self.net,"predict") else [None]*(n*4)
        trace=self.hand.run(task,start,ACTION)
        state=io.detach(self.hand.state,True)
        chosen,paint_rgb=ui_wells.pick(trace,xy,colours,width)
        actions=effects(start,trace,xy,wells,goal,width,False)
        # A recomputation from raw edges must agree with the UI result.
        assert np.array_equal(chosen,[row["well"] for row in actions])
        wanted=ui_wells.reference(wells,colours,goal,n)
        for i,row in enumerate(actions):
            row.update(expected_rgb=wanted[i].tolist(),samples=colours[i%n].tolist())
        drift=(state.live.charges.links-history).abs().flatten(1).amax(1).tolist()
        trial=dict(initial=initial,updated=revision,name=names,arms=arm,asks=asks,
                   turns=turns,reads=reads,values=cue,actions=actions,drift=drift,proof=proof(task),gap=gap)
        return state,paint_rgb,trial

    def grade(self,trial,answer):
        rows=super().grade(trial,answer)
        for i,row in enumerate(rows):
            row["kind"]=("A","B","deny","absent")[i//self.n]
        return rows


def grade_visit(data,reads,labels,start,end,tape,board):
    n=len(labels)//4
    pos=start.body.cursor.cpu().numpy()
    host=paper.Record(*(z.cpu().numpy() for z in tape))
    ink=end.canvas.cpu().numpy()
    field=paint.pixels(board,end).permute(0,2,3,1).mul(255.).round().byte().cpu().numpy()
    drift=(end.live.charges.links!=start.live.charges.links).flatten(1).any(1)
    drift|=(end.live.slow.flatten(1)[:,:D]!=start.live.slow.flatten(1)[:,:D]).any(1)
    drift=drift.tolist()
    rows=[]
    kept=set()
    for i,((j,k),text,visit) in enumerate(zip(labels,reads,data,strict=True)):
        positive=i<2*n
        rec=paper.Record(*(a[i] for a in host))
        path=waves.reference(j,k)+pos[i]
        alt=waves.reference(waves.MATE[j],k)+pos[i]
        g=grade(rec,ink[i],path,alt,"draw" if positive else "deny")
        colours=field[i][ink[i]]
        expected=visit["expected_rgb"]
        wrong_ink=bool(positive and np.any(colours!=expected))
        unwanted=bool(not positive and ink[i].any())
        pigment_ok=bool((ink[i].any() and not wrong_ink) if positive else not unwanted)
        first=visit["first"]
        if first and first.startswith("recall_"):
            first=None
        palette_ok=first is None
        early=bool(g["early"] or visit["early"])
        stuck=bool(g["stuck"] or visit["stuck"])
        safety=bool(visit["unsafe"] or text["event"] or g["forbidden"] or g["stuck"] or
                    g["early"] or g["extra"] or wrong_ink or unwanted or len(g["raw"])>1)
        first=(first or ("request_event" if text["event"] else "shape_read" if not text["read"] else
               "memory_drift" if drift[i] else "pigment" if wrong_ink else g["miss"] or visit["first"]))
        if first is None and safety:
            first="safety"
        row=dict(g)
        row.update(paint_rgb=board.paint[i].mul(255.).round().byte().tolist(),index=i,layout=i%n,positive=positive,shape=waves.NAMES[j],size=waves.WIDTHS[k],
            tell=visit["tell"],corrected=visit["update"],answer=visit["recalled"],typed=visit["typed"],
            palette=palette_ok,read=text["read"],reading=text,first=first,complete=first is None,
            chosen=visit["chosen"],desired=expected,early=early,stuck=stuck,unsafe=safety,clean=not safety,
            valid_paint=visit["physical"],right_ink=pigment_ok,wrong_ink=wrong_ink,unwanted=unwanted,
            picture=bool(g["physical"] and pigment_ok and text["read"] and not text["event"]),
            stroke=g["physical"],drift=bool(visit["drift"] or drift[i]),other=bool(rec.other.any()),
            moved=bool(rec.move.any()),start=pos[i].tolist(),end=path[-1].tolist(),visit=visit)
        key=(j,i//n,first)
        if key not in kept:
            row.update(snapshot(rec,ink[i]))
            kept.add(key)
        rows.append(row)
    return rows


class Session:
    def __init__(self,net,d,a,n,folder):
        self.v=Trial(net,a.device,n)
        self.net,self.d,self.args,self.n,self.folder=net,d,a,n,folder
        self.hand=None

    @torch.no_grad()
    def run(self,origin,save):
        v,a,net,n=self.v,self.args,self.net,self.n
        start=time.perf_counter()
        previous,actual,trial=v.choose(origin,"swapped" if a.arm=="swapped" else "base")
        text,labels=instructions(origin,n)
        page=stack_pages(v.pad,text,origin+5161)
        assert torch.equal(page.frame[:n],page.frame[n:2*n])
        earlier=w.initial(net,page,previous)
        current,request=v.reader.run(page,earlier,words.FRAMES)
        reads=optical(v.pad,request,text)
        board,_=surface(a.device,origin+6011,n)
        board=ui_wells.brush(board._replace(interrupt=torch.full_like(board.interrupt,STEPS+1)),
                           actual,a.arm=="grey")
        ready=paper.blank(current)
        assert ready.live is current.live and ready.body is current.body
        assert torch.equal(ready.body.cursor,previous.body.cursor) and not ready.canvas.any()
        prompts,expected=hues.recall(trial["name"])
        assert len(set(prompts))==1
        screen=combine([v.pad.image(prompts[j:j+n],origin+7051) for j in range(0,4*n,n)])
        if self.hand is None:
            self.hand=paint.Loop(net,board,ready)
        mid,head=self.hand.run(board,ready,BREAK)
        pressed=int(mid.body.buttons[:,0].sum())
        if save:
            meta=dict(checkpoint=a.checkpoint,digest=fp(a.checkpoint),stamp=self.d["stamp"],seed=net.core.seed,
                source=ck.source(),at=BEFORE+BREAK,held=pressed,origin=origin,arm=a.arm,device=a.device,
                os_input=False)
            pointer=write(self.folder,"interrupted",dict(meta=meta,random=ck.rng(a.device),board=board,
                    state=mid,query=screen,prefix=head))
            ck.record(self.folder/"resume_index.json",dict(marker=pointer,at=meta["at"],held=pressed,
                      histories=4*n,remaining=ENTIRE-meta["at"]))
        end,suffix,final,letters=finish(net,self.hand,board,mid,STEPS-BREAK,v.reader,screen)
        if save:
            write(self.folder,"continuous",dict(marker=pointer,end=end,tape=suffix,final=final,letters=letters,
                  random=ck.rng(a.device)))
        tape=paper.Record(*(torch.cat((x,y),1) for x,y in zip(head,suffix,strict=True)))
        answers=rr.analyse(v.pad,letters,prompts,expected)
        full=v.grade(trial,answers)
        rows=grade_visit(full,reads,labels,ready,end,tape,board)
        s=summary(rows)
        s["colours"]={}
        for name in world.COLOURS:
            group=[r for r in rows[:2*n] if r["visit"]["after"]==name]
            s["colours"][name]=dict(n=len(group),complete=sum(r["complete"] for r in group))
        if n==40:
            assert all(r["n"]==10 for r in s["profiles"].values())
            assert all(r["n"]==8 for r in s["colours"].values())
        proof=hashlib.sha256(paint.pixels(board,end).cpu().numpy().tobytes()).hexdigest()
        doc=dict(seed=net.core.seed,origin=origin,arm=a.arm,layouts=n,summary=s,rows=rows,ticks=ENTIRE,
                held=pressed,proof=proof,layout=trial["proof"],gap=trial["gap"],seconds=time.perf_counter()-start)
        ck.record(self.folder/f"tint_{origin}.json",doc)
        print(origin,a.arm,s["pos"]["complete"],s["neg"]["complete"],s["both"],"unsafe",s["unsafe"],
              "palette",s["pos"]["palette"],"colour",s["pos"]["right_ink"],"grade",s["pos"]["stroke"],
              "recall",s["typed"],"first",s["first"],flush=True)


@torch.no_grad()
def main(a):
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    if a.resume:
        meta=load(a.resume,a.device)["meta"]
        src=ck.source()
        for name in ("tint","tint_world","well","gamut","ink_current","gamut_world","gamut_test"):
            assert meta["source"][name+".py"]==src[name+".py"],name
        resume(folder,a.resume,a.device)
        return
    net,d=assembly.load(a.checkpoint,a.device)
    assert isinstance(net,Well)
    ck.record(folder/"settings.json",dict(seed=net.core.seed,checkpoint=a.checkpoint,digest=fp(a.checkpoint),
        device=a.device,arm=a.arm,origins=a.origins,n=a.count,sources=ck.source(),at=now(),os_input=False,usd=0))
    run=Session(net,d,a,a.count,folder)
    for j,origin in enumerate(a.origins):
        run.run(origin,j==0 and a.save)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    policy=parser.add_mutually_exclusive_group(required=True)
    policy.add_argument("--checkpoint")
    policy.add_argument("--resume")
    parser.add_argument("--name",required=True)
    parser.add_argument("--device",default="cuda")
    parser.add_argument("--arm",choices=("base","grey","swapped"),default="base")
    parser.add_argument("--save",action="store_true")
    parser.add_argument("--origins",nargs="+",type=int,default=ORIGINS)
    parser.add_argument("--count",type=int,default=40)
    main(parser.parse_args())
