"""One live visit. No applicant receives a tool ID, caption label, path or answer."""
import argparse
from collections import Counter
import hashlib
from pathlib import Path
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
from hue_margin import Margin
from hue_test import N,ACTION,Visit,combine
import hue_world as hues
import ink_board as paper
import paper_window as w
import read_reply as rr
from trainer import now
from visit_full import fp,write,read,transform_random,TOTAL
import wave_school as waves
from wave_test import STEPS,grade
from word_contact import D
from word_eval import stack_pages
import word_world as words


ORIGINS=(12010099,12030103)
BREAK=18
BEFORE=TOTAL*2+words.FRAMES*2+ACTION
ENTIRE=BEFORE+STEPS+TOTAL
assert ENTIRE==1040


def finish(net,hand,board,state,n,reader,query):
    end,suffix=hand.run(board,state,n)
    before=w.initial(net,query,end)
    assert before.live is end.live and before.body is end.body
    final,keys=reader.run(query,before,TOTAL)
    return end,suffix,final,keys


def instructions(origin,n):
    text,labels=waves.partition(origin+4201,n,True,True)
    yes,no=text[:n],text[2*n:3*n]
    return yes+yes+no+no,labels[:n]*4


def summary(rows):
    n=len(rows)//4
    keys=("read","physical","valid_paint","right_ink","picture","positive","stroke","complete","clean",
          "palette","tell","corrected","answer","typed","early","stuck","unsafe","drift","forbidden",
          "other","proposed","applied","veto","wrong_ink","unwanted","started","finished","moved")
    def details(group):
        result={k:sum(r[k] for r in group) for k in keys}
        result["n"]=len(group)
        result["first"]=dict(Counter(r["first"] for r in group if r["first"]))
        for col in ("coverage","stray","coverage1","stray1","end_error"):
            vals=[r[col] for r in group if r[col] is not None and r["positive"]]
            result["mean_"+col]=float(np.mean(vals)) if vals else None
        return result
    s=details(rows)
    s["pos"]=details(rows[:2*n])
    s["neg"]=details(rows[2*n:])
    s["profiles"]={name:details([r for r in rows[:2*n] if r["shape"]==name]) for name in waves.NAMES}
    s["both"]=sum(a["complete"] and b["complete"] for a,b in zip(rows[:n],rows[n:2*n]))
    s["pairs"]=n
    return s


def grade_visit(data,reads,labels,start,end,tape,board):
    n=len(labels)//4
    pos=start.body.cursor.cpu().numpy()
    host=paper.Record(*(z.cpu().numpy() for z in tape))
    ink=end.canvas.cpu().numpy()
    field=paint.pigment(paint.pixels(board,end)).cpu().numpy()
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
        expected=visit["desired"]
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
        row.update(index=i,layout=i%n,positive=positive,shape=waves.NAMES[j],size=waves.WIDTHS[k],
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
        self.v=Visit(net,a.device,n)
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
        board=paint.brush(board._replace(interrupt=torch.full_like(board.interrupt,STEPS+1)),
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
        proof=hashlib.sha256(paint.pixels(board,end).cpu().numpy().tobytes()).hexdigest()
        doc=dict(seed=net.core.seed,origin=origin,arm=a.arm,layouts=n,summary=s,rows=rows,ticks=ENTIRE,
                held=pressed,proof=proof,layout=trial["proof"],gap=trial["gap"],seconds=time.perf_counter()-start)
        ck.record(self.folder/f"postcard_{origin}.json",doc)
        print(origin,a.arm,s["pos"]["complete"],s["neg"]["complete"],s["both"],"unsafe",s["unsafe"],
              "palette",s["pos"]["palette"],"colour",s["pos"]["right_ink"],"grade",s["pos"]["stroke"],
              "recall",s["typed"],"first",s["first"],flush=True)


def load(item,device):
    with torch.serialization.safe_globals([paint.Canvas,paper.Live,paper.Record]):
        return read(item,device)


@torch.no_grad()
def resume(folder,marker,device):
    item=load(marker,device)
    m=item["meta"]
    assert m["os_input"] is False and device==m["device"] and fp(m["checkpoint"])==m["digest"]
    files=ck.source()
    for k in ("postcard","coloured_canvas","ink_board","core","page","paper_window","contract",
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
    result=dict(seed=m["seed"],at=m["at"],held=m["held"],ticks=ENTIRE-m["at"],histories=len(keys),gaps=gaps,
                events_exact=same,passed=same and m["held"]>0 and max(gaps.values())<=1.e-6)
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
    assert isinstance(net,Margin)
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
    parser.add_argument("--count",type=int,default=N)
    main(parser.parse_args())
