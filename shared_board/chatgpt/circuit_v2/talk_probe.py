"""Optical and physical controls from an imposed waiting state.

This is deliberately not a full interrupted visit. The initial noun,
phase and active pending contact are all privileged test stimuli.
"""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
import assembly
import checkpoint as ck
import paper_window as w
import pause_school as school
from pending import Pending
import read_reply
from trainer import now
from visit_full import fp,TOTAL


@torch.no_grad()
def check(a):
    net,d=assembly.load(a.checkpoint,a.device)
    assert isinstance(net,Pending)
    base=ck.private(a.name)
    base.mkdir(exist_ok=False)
    info=dict(seed=net.core.seed,checkpoint=a.checkpoint,sha256=fp(a.checkpoint),
         stage=d["config"]["stage"],device=a.device,usd=0,os_input=False,privileged=True)
    ck.record(base/"settings.json",dict(**info,sources=ck.source(),at=now()))
    pad=w.Pad(a.device)
    inputs=[r for r in school.prompts("held") if r[1]==0]
    n=len(inputs)
    ask=[f for f,_,j,k in inputs]
    answer=[school.answer(0,j) for f,_,j,k in inputs]
    tests=[]
    session=None
    for index,mode in enumerate(("held","other","foreign")):
        screen=pad.image(ask,school.CHECK,arm="foreign" if mode=="foreign" else "base")
        s=w.initial(net,screen)
        live=s.live
        live.pause.pending.fill_(1.)
        # An imposed topic. Never used to initialise scored visits.
        for i,(_,_,j,k) in enumerate(inputs):
            live.arm.features[i,4+(k+int(mode=="other"))%4]=1.
        before=live.charges.links.clone()
        if session is None:
            session=w.Loop(net,pad,screen)
        after,tape=session.run(screen,s,TOTAL)
        rows=read_reply.analyse(pad,tape,ask,answer if mode=="held" else [""]*n,negative=mode=="foreign")
        written=(after.live.charges.links!=before).flatten(1).any(1)
        z=dict(mode=mode,n=len(rows),seen=sum(r["seen"] for r in rows),typed=sum(r["typed"] for r in rows),
             complete=sum(q["complete"] for q in rows),attempts=sum(r["presses"]>0 for r in rows),
             spoken=int((after.live.pause.talk.offer[:,:1]>.5).sum()),writes=int(written.sum()),
             motion=sum(q["button"] or q["motion"] for q in rows),
             nonzero=int((after.live.pause.talk.consent!=0.).sum()))
        tests.append(dict(summary=z,rows=rows))
        print(z,next((r for r in rows if not r["complete"]),None),flush=True)
    ck.record(base/"optical_ask.json",dict(**info,tests=tests))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--name",required=True)
    p.add_argument("--device",default="cpu")
    check(p.parse_args())
