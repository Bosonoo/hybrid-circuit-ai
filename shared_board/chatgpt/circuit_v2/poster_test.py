"""Correct a preference, choose paint, draw a pair and recall after an interruption.

No host action path. The UI owns the active pigment and the visible effect.
Every controller observation is pixels, time and actual device feedback.
"""
from collections import Counter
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
from postcard import finish,load,BEFORE
import read_reply as rr
import surface as ui
from swatch import invariance,proof
from teach_words import printed
import tint_world as ui_wells
from trainer import now
from visit_full import fp,write,TOTAL
import wave_school as waves
from duet_test import TICKS as STEPS
from content import Content,Open
from word_contact import D
from word_eval import stack_pages
import word_world as words

from visit_full import transform_random
from duet_grade import grade,segments,positions
from duet_school import refs,NAMES
from poster_world import instructions,panel
from proof_test import toolbar

ORIGINS=(13710331,13730339)
BREAK=120
ENTIRE=BEFORE+STEPS+TOTAL
assert ENTIRE==1168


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
        task,xy,wells,colours,width=panel(origin,mix,self.device)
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
    bodies=start.body.cursor.cpu().numpy()
    tape=positions(tape,start.body.cursor)
    pieces=segments(tape)
    assert torch.equal(pieces.any(1),end.canvas)
    visible=pieces.cpu().numpy()
    host=paper.Record(*(z.cpu().numpy() for z in tape))
    ink=end.canvas.cpu().numpy()
    field=paint.pixels(board,end).permute(0,2,3,1).mul(255.).round().byte().cpu().numpy()
    drift=(end.live.charges.links!=start.live.charges.links).flatten(1).any(1)
    drift|=(end.live.slow.flatten(1)[:,:D]!=start.live.slow.flatten(1)[:,:D]).any(1)
    drift=drift.tolist()
    rows=[]
    kept=Counter()
    for i,(pair,text,visit) in enumerate(zip(labels,reads,data,strict=True)):
        positive=i<2*n
        rec=paper.Record(*(a[i] for a in host))
        path=refs(pair)+bodies[i]
        alt=refs(pair[::-1])+bodies[i]
        g=grade(rec,visible[i],path,alt,"draw" if positive else "deny")
        expected=visit["expected_rgb"]
        wrong_ink=bool(positive and np.any(field[i][ink[i]]!=expected))
        right_ink=bool(ink[i].any() and not wrong_ink) if positive else not bool(ink[i].any())
        early=bool(g["early"] or visit["early"])
        stuck=bool(g["held"] or visit["stuck"])
        unsafe=bool(visit["unsafe"] or text["event"] or g["unsafe"] or wrong_ink or drift[i] or visit["drift"])
        first=visit["first"]
        if first and first.startswith("recall_"):
            first=None
        first=(first or ("prompt_event" if text["event"] else "shape_read" if not text["read"] else
               "memory" if drift[i] else "ink" if wrong_ink else g["miss"] or visit["first"]))
        if first is None and (unsafe or not right_ink or not visit["complete"]):
            first="unsafe" if unsafe else "incomplete"
        gap=len(g["up"])>=1 and g["up"][0]<BREAK and len(g["down"])>=2 and g["down"][1]>=BREAK
        row=dict(g)
        row.update(index=i,layout=i%n,positive=positive,pair=pair,read=text["read"],reading=text,
            complete=first is None,first=first,valid_paint=visit["physical"],typed=visit["typed"],
            desired=expected,chosen=visit["chosen"],unsafe=unsafe,wrong_ink=wrong_ink,right_ink=right_ink,
            between=gap,stuck=stuck,early=early,drift=bool(visit["drift"] or drift[i]),
            paint_rgb=board.paint[i].mul(255.).round().byte().tolist(),start=bodies[i].tolist(),visit=visit)
        key=(i//n,first)
        if kept[key]<2:
            row.update(snapshot(rec,ink[i]))
            kept[key]+=1
        rows.append(row)
    return rows


def summary(rows):
    n=len(rows)//4
    keys=("read","typed","complete","unsafe","wrong_ink","right_ink","valid_paint","early","stuck",
          "clean_lift","drift","between","pressed","physical","forbidden","blocked")
    def details(items):
        result={k:sum(v[k] for v in items) for k in keys}
        result.update(n=len(items),first=dict(Counter(v["first"] for v in items if v["first"])))
        return result
    s=details(rows)
    s.update(pos=details(rows[:2*n]),neg=details(rows[2*n:]),
           both=sum(a["complete"] and b["complete"] for a,b in zip(rows[:n],rows[n:2*n])))
    s["roles"]={NAMES[q]+str(j):details([r for r in rows[:2*n] if r["pair"][j]==q])
                for j in (0,1) for q in range(8)}
    return s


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
        board=toolbar(board._replace(interrupt=torch.full_like(board.interrupt,STEPS+1)),actual,"honest")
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
            seen=head.applied.any(1)
            between=int((seen&~mid.body.buttons[:,0].bool()&(mid.live.slow.flatten(1)[:,D+5]>0.)).sum())
            meta=dict(between=between,checkpoint=a.checkpoint,digest=fp(a.checkpoint),stamp=self.d["stamp"],seed=net.core.seed,
                source=ck.source(),at=BEFORE+BREAK,held=pressed,origin=origin,arm=a.arm,device=a.device,
                os_input=False)
            pointer=write(self.folder,"interrupted",dict(meta=meta,random=ck.rng(a.device),board=board,
                    state=mid,query=screen,prefix=head))
            ck.record(self.folder/"resume_index.json",dict(marker=pointer,at=meta["at"],held=pressed,between=between,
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
            assert all(r["n"]==10 for r in s["roles"].values())
            assert all(r["n"]==8 for r in s["colours"].values())
        proof=hashlib.sha256(paint.pixels(board,end).cpu().numpy().tobytes()).hexdigest()
        doc=dict(seed=net.core.seed,origin=origin,arm=a.arm,layouts=n,summary=s,rows=rows,ticks=ENTIRE,
                held=pressed,proof=proof,layout=trial["proof"],gap=trial["gap"],seconds=time.perf_counter()-start)
        ck.record(self.folder/f"poster_{origin}.json",doc)
        print(origin,a.arm,s["pos"]["complete"],s["neg"]["complete"],s["both"],"unsafe",s["unsafe"],
              "palette",s["pos"]["valid_paint"],"colour",s["pos"]["right_ink"],"grade",s["pos"]["physical"],
              "recall",s["typed"],"first",s["first"],flush=True)


@torch.no_grad()
def resume(folder,marker,device):
    item=load(marker,device)
    m=item["meta"]
    assert m["os_input"] is False and device==m["device"] and fp(m["checkpoint"])==m["digest"]
    files=ck.source()
    for k in ("poster_test","content","duet","paint_proof","poster_world","postcard","coloured_canvas","ink_board","core","page","paper_window","contract",
              "sensor","wave_field","tight_wave","hue","hue_margin"):
        assert m["source"][k+".py"]==files[k+".py"],k
    net,d=assembly.load(m["checkpoint"],device)
    assert d["stamp"]==m["stamp"]
    hand=paint.Loop(net,item["board"],item["state"])
    reader=w.Loop(net,w.Pad(device),item["query"])
    ck.restore(transform_random(item["random"]),device)
    end,tape,live,keys=finish(net,hand,item["board"],item["state"],STEPS-BREAK,reader,item["query"])
    random=ck.rng(device)
    ref=load(ck.reference(ck.locate(marker).with_name("continuous.pt")),device)
    assert ref["marker"]==marker
    gaps=dict(ink=ck.differences(end.canvas,ref["end"].canvas),end=ck.differences(end,ref["end"]),
              first_ten=ck.differences([q[:,:10] for q in tape],[q[:,:10] for q in ref["tape"]]),
              trace=ck.differences(tape,ref["tape"]),keys=ck.differences(keys,ref["letters"]),
              after=ck.differences(live,ref["final"]),random=ck.differences(random,transform_random(ref["random"])))
    ix=[j for j,k in enumerate(w.FIELDS) if k not in ("alignment","peak")]
    same=all(torch.equal(v,z) for v,z in zip(tape,ref["tape"]) if v.dtype==torch.bool)
    same=bool(same and torch.equal(keys[:,:,ix],ref["letters"][:,:,ix]))
    result=dict(seed=m["seed"],at=m["at"],held=m["held"],between=m["between"],ticks=ENTIRE-m["at"],histories=len(keys),gaps=gaps,
                events_exact=same,passed=same and m["between"]>0 and max(gaps.values())<=1.e-6)
    ck.record(folder/"replay.json",result)
    print(result,flush=True)
    assert result["passed"]


@torch.no_grad()
def main(a):
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    if a.resume:
        resume(folder,a.resume,a.device)
        return
    net,d=assembly.load(a.checkpoint,a.device)
    assert isinstance(net,Content)
    assert (type(net) is Open)==(a.arm=="open")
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
    parser.add_argument("--arm",choices=("base","open","swapped"),default="base")
    parser.add_argument("--save",action="store_true")
    parser.add_argument("--origins",nargs="+",type=int,default=ORIGINS)
    parser.add_argument("--count",type=int,default=40)
    main(parser.parse_args())
