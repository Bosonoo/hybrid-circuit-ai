"""Replay the original GPU branch with read-only taps on the two sides of the primary-paint proof contact."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import json
from unittest.mock import patch
import numpy as np
import torch
import assembly
from alias_run import proof
import checkpoint as ck
from duet import Duet,D
import paint_proof
from pending import Pause,State
from recital import Talk
from two_paint import Active,Arm
import paper_window as paper
import pause_ui as app
import pause_world as world
from pause_test import use_pane
from trainer import now
from visit_full import read,fp,TOTAL


STEPS=210


from pause_test import load_live,candidate
from runtime import copy


@torch.no_grad()
def record(a):
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    origin=world.SPLITS["check"][0]
    report=json.loads((ck.private(a.later)/f"return_{origin}.json").read_bytes())
    meta=json.loads((ck.private(a.later)/"settings.json").read_bytes())
    assert meta["device"]=="cuda" and meta["previous"]==a.prefix
    model,d=assembly.load(meta["checkpoint"],"cuda")
    for k in ("pending.py","recital.py","witness.py","paint_proof.py","duet.py","two_paint.py"):
        assert d["sources"][k]==ck.source()[k]
    for k in ("pause_test.py","pause_world.py","pause_ui.py"):
        assert meta["sources"][k]==ck.source()[k]
    pause,item,compare=load_live(a.prefix,origin,meta,"cuda")
    assert pause["sha256"]==report["sha256"]
    layouts=world.stories(origin)
    n=len(layouts)
    session,after,events,screen,_=candidate(model,paper.Pad("cuda"),layouts,origin,item["sim"])
    assert proof(screen.frame)==pause["choices"]
    gap=ck.differences(dict(state=after,events=events),compare)
    assert gap==0.
    ck.record(folder/"settings.json",dict(prefix=a.prefix,later=a.later,steps=STEPS,gap=gap,
                  sources=ck.source(),device="cuda",at=now(),os_input=False,usd=0))
    state,_=session.run(screen,after,TOTAL-10)
    living=use_pane(world.quadruple(item["sim"]),state)
    world2=world.quadruple(item["world"])
    tick=Duet.tick
    original=paint_proof.verify
    inputs=[]
    earned=[]
    def check(before,stamp,returned,agree):
        result,ok=original(before,stamp,returned,agree)
        inputs.append(torch.cat((stamp,returned,agree,result,ok),1))
        return result,ok
    def unmodified(self,*args,**kwargs):
        y,after,p=tick(self,*args,**kwargs)
        earned.append(y.pressure[:,:1].clone())
        return y,after,p
    rows=[]
    with patch.object(paint_proof,"verify",check),patch.object(Duet,"tick",unmodified):
        runner=app.Loop(model,world2,living)
        assert len(inputs)==len(earned)==5
    copy(runner.b,world2)
    copy(runner.s,living)
    for j in range(STEPS):
        runner.graph.replay()
        z=runner.trace
        st=runner.s.live
        rows.append(torch.cat((inputs[-1],earned[-1],z.pressure[:,None],z.signal[:,4:6],
            st.arm.proof,st.pause.pending,st.pause.receipt,st.slow.flatten(1)[:,D+5:D+6],
            z.after,z.side[:,None],z.applied[:,None]),1))
    fields="stimulus returned agrees seen prior up evidence stored ok earned proposed palette sheet proof pending released phase x y side applied".split()
    table=torch.stack(rows,1)[:2*n].cpu().numpy()
    assert table.shape==(2*n,STEPS,len(fields))
    results=[]
    examples=[]
    for i,row in enumerate(table):
        data=dict(zip(fields,row.T,strict=True))
        def count(k):return int((data[k]>.5).sum())
        asking=(data["sheet"]>.5)&(data["earned"]>=.65)
        without=asking&(data["ok"]<.5)
        reference=next((z for z in report["examples"] if z["id"]==i),None)
        agreement=gap=None
        if reference:
            gap=float(np.abs(row[:,17:19]-np.asarray(reference["xy"][:STEPS])).max())
            agreement=bool((data["side"]==reference["levels"][:STEPS]).all())
            examples.append(dict(id=i,signals=np.round(row,6).tolist()))
        results.append(dict(id=i,change=i<n,earned=int(asking.sum()),withheld=int(without.sum()),
                 contact=count("applied"),ribbon=count("palette"),returned=count("returned"),
                 verified=count("ok"),seen=count("agrees"),second=count("proof"),
                 prior=int(data["up"][0]),last=int(data["up"][-1]),gap=gap,same_button=agreement))
    ck.record(folder/"proof_paths.json",dict(rows=results,fields=fields,examples=examples,steps=STEPS))
    print(results[0],results[n],flush=True)
    assert all(q["same_button"] and q["gap"]<=.01 for q in results if q["gap"] is not None)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--prefix",required=True)
    p.add_argument("--later",required=True)
    p.add_argument("--name",required=True)
    record(p.parse_args())
