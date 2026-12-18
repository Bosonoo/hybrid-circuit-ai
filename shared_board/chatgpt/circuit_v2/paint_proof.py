"""Confirmation voltages in the same state, using rendered light and applied edges.

No selected tool ID, answer, cursor target or click permission from the UI.
The position of the visible colour sample is a supplied display convention.
"""
from dataclasses import asdict,replace
from pathlib import Path
import sys
import argparse
import json
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
import torch.nn.functional as F
import assembly
import checkpoint as ck
import contract as io
from page import header
from surround import Surround
from trainer import now
from visit_full import fp,write
from word_contact import identify,D

BASE=D+6


def sample(rgb,expected):
    # Top and bottom edges of a visibly framed colour well in the toolbar.
    bright=rgb[:,:,2:4,104:124].mean((1,2,3))[:,None]
    dark=rgb[:,:,14:16,104:124].mean((1,2,3))[:,None]
    visible=(bright-dark)>.65
    colour=rgb[:,:,6:12,108:120].mean((2,3))
    distance=(colour-expected).norm(dim=1,keepdim=True)
    return visible,(distance<=.11)&visible


def verify(before,stamp,returned,agree):
    seen,prior,up,a,b=before.split(1,1)
    rising=(stamp&(prior<.5))
    pending=stamp|(seen>.5)
    receipt=(stamp&returned)|((up>.5)&~rising)
    evidence=agree&receipt&pending
    record=torch.cat((pending,stamp,receipt,evidence,(a>.5)&evidence),1).float()
    ok=~pending|(evidence&(b>.5))
    return record,ok


class Proof(Surround):
    def __init__(self,seed):
        super().__init__(seed)
        self.disconnect=False

    def tick(self,obs,st,text=None,valid=None,cut=False):
        if cut:
            return super().tick(obs,st,text,valid,cut)
        rgb=obs.pixels
        _,word,ready=self.bias(st)
        owner=identify(rgb[:,1,:8,:8].flatten(1))&~header(rgb)[:,None]
        fresh=owner&obs.fresh[:,None]
        stimulus=(word>.7)&(ready>.5)&owner
        returned=(st.held[:,:1]>.5)&(obs.buttons[:,:1]<.5)
        gain,_=self.focus(obs,st)
        active=gain>.5
        shown,match=sample(rgb,self.predict(st))
        record,ok=verify(st.slow.flatten(1)[:,BASE:BASE+5],stimulus,returned,match&fresh&active)
        # A sample is a visual comparison, not a spatial movement cue.
        axis=rgb[:,0:1,2:16,104:124]-rgb[:,2:3,2:16,104:124]
        drop=F.pad(.5*axis*(shown&active)[:,:,None,None],(104,4,2,112))
        filtered=torch.cat((rgb[:,:1]-drop,rgb[:,1:2],rgb[:,2:]+drop),1)
        y,state,p=super().tick(obs._replace(pixels=filtered),st,text,valid,cut)
        slow=state.slow.flatten(1)
        stored=torch.cat((slow[:,:BASE],record,slow[:,BASE+5:]),1)
        if not self.disconnect:
            left=y.pressure[:,:1]*(ok|~active)
            y=y._replace(pressure=torch.cat((left,y.pressure[:,1:]),1))
        return y,state._replace(slow=stored.reshape_as(state.slow)),p


@torch.no_grad()
def revise(a):
    model,d=assembly.load(a.checkpoint,"cpu")
    assert type(model) is Surround and d["config"]["stage"]=="rehearse_surround"
    src=ck.source()
    for key in ("surround","coat","well","gamut","ink_current","hue","hue_margin","draft","wave_field","tight_wave","contract","colour"):
        assert d["sources"][key+".py"]==src[key+".py"],key
    parent=json.loads((ck.locate(a.checkpoint).parent/"surround.json").read_bytes())
    assert parent["verified"] and parent["sha256"]==fp(a.checkpoint)
    cfg=replace(io.Config(**d["config"]),stage="rehearse_proof")
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    info=dict(seed=cfg.seed,parent=a.checkpoint,digest=fp(a.checkpoint),
              inherited=True,updates=0,solves=0,device="cpu",os_input=False,usd=0)
    ck.record(folder/"settings.json",dict(**info,sources=src,at=now()))
    doc=dict(d,config=asdict(cfg),stamp=cfg.stamp(),sources=src,traces=info)
    pt=write(folder,"u000250",doc)
    restored,saved=assembly.load(pt,"cpu")
    assert type(restored) is Proof
    assert ck.differences(model.state_dict(),restored.state_dict())==0.
    for k in ("ctx","scene","stream_position","model","optimizer","scheduler","random"):
        assert ck.differences(saved[k],d[k])==0.,k
    ck.record(folder/"receipt.json",dict(**info,checkpoint=pt,sha256=fp(pt),verified=True,
              dimensions=restored.dimensions(restored.initial(1))))
    print(pt,"identical inherited weights and live state",flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--checkpoint",required=True)
    cli.add_argument("--name",required=True)
    from paint_proof import revise as run
    run(cli.parse_args())
