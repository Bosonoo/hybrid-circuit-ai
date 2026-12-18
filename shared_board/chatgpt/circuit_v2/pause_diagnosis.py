"""Read-only taps on the two sides of the primary-paint proof contact."""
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


def half(thing,n):
    if isinstance(thing,tuple):
        return type(thing)(*(half(v,n) for v in thing))
    return torch.cat([thing[:n],thing[:n]],0)


@torch.no_grad()
def record(a):
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    origin=world.SPLITS["check"][0]
    pause=json.loads((ck.private(a.prefix)/f"pause_{origin}.json").read_bytes())
    report=json.loads((ck.private(a.later)/f"return_{origin}.json").read_bytes())
    assert pause["sha256"]==report["sha256"]==fp(pause["snapshot"])
    with torch.serialization.safe_globals([State,Pause,Talk,Active,Arm,app.State,app.Board,app.Events]):
        item=read(pause["snapshot"],"cpu")
    assert proof(item["world"].frames)==pause["board"]
    model,d=assembly.load(item["checkpoint"],"cpu")
    for k in ("pending.py","recital.py","witness.py","paint_proof.py","duet.py","two_paint.py"):
        assert d["sources"][k]==ck.source()[k]
    ck.record(folder/"settings.json",dict(prefix=a.prefix,later=a.later,steps=STEPS,
                  sources=ck.source(),at=now(),os_input=False,usd=0))
    layouts=world.stories(origin)
    n=len(layouts)
    pad=paper.Pad("cpu")
    screen,_=world.resolutions(pad,layouts,origin)
    if proof(screen.frame)!=pause["choices"]:
        # CUDA converts the eight-bit atlas with a reciprocal multiply.
        # Verify the entire displayed input, independently of the policy.
        from page_fit import marks
        original=screen.frame.clone()
        pad.atlas=(pad.atlas*255.).round()*(1./255.)
        pad.glyphs=marks(pad)
        screen,_=world.resolutions(pad,layouts,origin)
        if proof(screen.frame)!=pause["choices"]:
            if not torch.cuda.is_available():
                raise ValueError("An identical renderer is required")
            rendered,_=world.resolutions(paper.Pad("cuda"),layouts,origin)
            screen=paper.Screen(*(v.cpu() for v in rendered))
        delta=float((screen.frame-original).abs().max())
        ck.record(folder/"light.json",dict(gap=delta,exact=proof(screen.frame)==pause["choices"]))
        assert delta<.000001
    assert proof(screen.frame)==pause["choices"]
    screen=type(screen)(*(x[:2*n] for x in screen))
    base=half(item["sim"],n)
    world2=half(item["world"],n)
    s=paper.initial(model,screen,base)
    state,tape=paper.Loop(model,pad,screen).run(screen,s,TOTAL)
    living=use_pane(base,state)
    print("resolutions",living.live.pause.talk.consent.flatten().tolist(),flush=True)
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
        for j in range(STEPS):
            living,z=app.tick(model,world2,living)
            st=living.live
            assert len(inputs)==len(earned)==j+1
            rows.append(torch.cat((inputs[-1],earned[-1],z.pressure[:,None],z.signal[:,4:6],
                st.arm.proof,st.pause.pending,st.pause.receipt,st.slow.flatten(1)[:,D+5:D+6],
                z.after,z.side[:,None],z.applied[:,None]),1))
    fields="stimulus returned agrees seen prior up evidence stored ok earned proposed palette sheet proof pending released phase x y side applied".split()
    table=torch.stack(rows,1).cpu().numpy()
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


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--prefix",required=True)
    p.add_argument("--later",required=True)
    p.add_argument("--name",required=True)
    record(p.parse_args())
