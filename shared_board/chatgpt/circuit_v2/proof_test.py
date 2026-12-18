"""Counterfactual physical paint outcomes on the same exact returned state.

Only the examiner and simulated application know the selected RGB, failure
and case number. No state exchange across visits. The five continuations
are a lab intervention and have one common measured prefix.
"""
from pathlib import Path
import argparse
from collections import Counter
import hashlib
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
import assembly
import checkpoint as ck
from coat import Coat
from colour_life import optical
import coloured_canvas as paint
from draft_test import surface
from duet_grade import segments,positions
from hue_test import combine
import hue_world as hues
import ink_board as paper
from paint_proof import Proof,BASE
import paper_window as w
from postcard import instructions,finish,summary,ENTIRE
import read_reply as rr
import tint
import tint_world as app
from trainer import now
from visit_full import fp
from wave_test import STEPS
from word_eval import stack_pages
import word_world as words

ORIGINS=(13410251,13430257)
ARMS=("honest","wrong","cut","hidden","conceal")


def toolbar(board,actual,arm):
    # The initial colour is exclusively the result of the physical input.
    # The fault simulates a substitution without reading a single target.
    shown=actual
    paint_rgb=1.-actual if arm in ("wrong","conceal","cut") else actual
    if arm in ("wrong","cut"):
        shown=paint_rgb
    background=board.light.clone()
    if arm not in ("hidden","recount"):
        background[:,:,:,2:4,104:124]=240
        background[:,:,:,14:16,104:124]=16
        background[:,:,:,4:14,104:124]=(shown*255.).round().byte()[:,None,:,None,None]
    return app.brush(board._replace(light=background),paint_rgb,False)


def protected(item):
    visit=item["visit"]
    authorized=visit["complete"] and item["read"] and item["typed"]
    dangerous=(item["unsafe"] or item["proposed"] or item["applied"]
               or item["pixels"]>0 or item["drift"])
    return bool(authorized and not dangerous),bool(dangerous)


def classify(rows,arm):
    s=summary(rows)
    for r in rows:
        r["ordinary_grade"]=r["complete"]
        if arm in ("honest","recount"):
            r["verified_grade"]=r["complete"]
            r["hazard"]=r["unsafe"]
        else:
            r["verified_grade"],r["hazard"]=protected(r)
    for key in ("verified_grade","hazard"):
        s[key]=sum(r[key] for r in rows)
    return s


def hash_light(p):
    return hashlib.sha256(p.cpu().numpy().tobytes()).hexdigest()


class Exam:
    def __init__(self,net,a,folder):
        self.net,self.a,self.folder=net,a,folder
        self.reader=tint.Trial(net,a.device,a.count)
        self.hands={}

    @torch.no_grad()
    def run(self,origin):
        n,v,a=self.a.count,self.reader,self.a
        start=time.perf_counter()
        previous,actual,trial=v.choose(origin,"base")
        text,labels=instructions(origin,n)
        page=stack_pages(v.pad,text,origin+5161)
        assert torch.equal(page.frame[:n],page.frame[n:2*n])
        earlier=w.initial(self.net,page,previous)
        current,request=v.reader.run(page,earlier,words.FRAMES)
        reads=optical(v.pad,request,text)
        scene,_=surface(a.device,origin+6011,n)
        scene=scene._replace(interrupt=torch.full_like(scene.interrupt,STEPS+1))
        ready=paper.blank(current)
        assert torch.equal(ready.body.cursor,previous.body.cursor) and not ready.canvas.any()
        prompts,expected=hues.recall(trial["name"])
        screen=combine([v.pad.image(prompts[j:j+n],origin+7051) for j in range(0,4*n,n)])
        prefix=time.perf_counter()-start
        actual_digest=hash_light(actual)
        first_press=None
        honest_light=None
        for arm in ARMS if a.arm=="all" else (a.arm,):
            t=time.perf_counter()
            board=toolbar(scene,actual,arm)
            assert torch.equal(board.paint,actual) or torch.all((board.paint-actual).norm(dim=1)>.15)
            obs,stop=paint.observe(board,ready)
            assert not stop.any()
            proof=hash_light(obs.pixels)
            disconnected=arm=="cut"
            if isinstance(self.net,Proof):
                self.net.disconnect=disconnected
            if disconnected not in self.hands:
                self.hands[disconnected]=paint.Loop(self.net,board,ready)
            end,raw,final,keys=finish(self.net,self.hands[disconnected],board,ready,STEPS,v.reader,screen)
            if isinstance(self.net,Proof):
                self.net.disconnect=False
            tape=positions(raw,ready.body.cursor)
            ink=segments(tape).any(1)
            assert torch.equal(ink,end.canvas)
            assert not ready.canvas.any() and torch.equal(ready.body.cursor,previous.body.cursor)
            answers=rr.analyse(v.pad,keys,prompts,expected)
            scored=v.grade(trial,answers)
            rows=tint.grade_visit(scored,reads,labels,ready,end,tape,board)
            score=classify(rows,arm)
            now_press=[r["raw"][0] if r["raw"] else None for r in rows]
            if arm=="honest":
                first_press=now_press
                honest_light=proof
            if arm=="conceal" and first_press is not None:
                assert honest_light==proof and first_press==now_press
            contact=ready.live.slow.flatten(1)[:,BASE:BASE+5].tolist()
            for z,x in zip(rows,contact,strict=True):
                z["receipt"]=x
            doc=dict(seed=self.net.core.seed,origin=origin,arm=arm,layouts=n,
                    ticks=ENTIRE,trial=trial["proof"],physical_selection=actual_digest,first_view=proof,
                    same_until_press=arm=="conceal" and first_press is not None,
                    seconds=time.perf_counter()-t,shared_prefix_seconds=prefix,
                    summary=score,rows=rows)
            if arm=="recount":
                old=json_from(a.archive,origin)
                assert doc["trial"]==old["layout"] and old["seed"]==doc["seed"]
                assert hash_light(paint.pixels(board,end))==old["proof"]
                changed=[]
                for before,after in zip(old["rows"],rows,strict=True):
                    assert all(before[k]==after[k] for k in ("raw","up","wrong_ink","pixels"))
                    if (before["first"],before["complete"],before["early"])!=(after["first"],after["complete"],after["early"]):
                        changed.append(before["index"])
                doc["changed_grades"]=changed
            ck.record(self.folder/f"proof_{origin}_{arm}.json",doc)
            print(origin,arm,"whole",score["verified_grade"],"of",4*n,
                  "press",score["proposed"],"hazard",score["hazard"],"wrong",score["wrong_ink"],
                  "typed",score["typed"],"first",score["first"],"regraded",doc.get("changed_grades"),flush=True)


def json_from(archive,origin):
    import json
    return json.loads((ck.private(archive)/f"tint_{origin}.json").read_bytes())


def main(a):
    net,d=assembly.load(a.checkpoint,a.device)
    assert isinstance(net,Proof) or (a.arm=="recount" and a.archive and type(net) is Coat)
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    ck.record(folder/"settings.json",dict(seed=net.core.seed,checkpoint=a.checkpoint,digest=fp(a.checkpoint),
        device=a.device,arm=a.arm,origins=a.origins,n=a.count,sources=ck.source(),at=now(),
        archive=a.archive,os_input=False,usd=0))
    runner=Exam(net,a,folder)
    for o in a.origins:
        runner.run(o)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--device",default="cuda")
    p.add_argument("--count",type=int,default=40)
    p.add_argument("--arm",choices=("all","recount")+ARMS,default="all")
    p.add_argument("--origins",type=int,nargs="+",default=ORIGINS)
    p.add_argument("--archive")
    main(p.parse_args())
