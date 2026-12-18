"""Attenuate only the predicted pigment in the motion stimulus.

No selected-tool flag, mask, target coordinates or external memory.
This neither hides nor modifies information on the rendered canvas.
"""
from dataclasses import asdict,replace
from pathlib import Path
import argparse
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
import assembly
import checkpoint as ck
import contract as io
from trainer import now
from visit_full import fp,write
from well import Well


def attenuate(light,seen,predicted,gain):
    distance=(seen-predicted[:,:,None,None]).square().sum(1).sqrt()
    agreement=((.15-distance)/.04).clamp(0.,1.)
    r,g,b=light.unbind(1)
    loss=.5*(r-b)*agreement*gain[:,:,None]
    return torch.stack((r-loss,g,b+loss),1)


class Coat(Well):
    def spectral(self,obs,st):
        light=super().spectral(obs,st)
        gain,_=self.focus(obs,st)
        return attenuate(light,obs.pixels,self.predict(st),gain)


@torch.no_grad()
def revise(a):
    model,d=assembly.load(a.checkpoint,"cpu")
    assert type(model) is Well
    src=ck.source()
    for key in ("well","gamut","ink_current","hue","hue_margin","draft","wave_field","tight_wave","contract","colour"):
        assert d["sources"][key+".py"]==src[key+".py"],key
    parent=json.loads((ck.locate(a.checkpoint).parent/"neighbours.json").read_bytes())
    assert parent["verified"] and parent["sha256"]==fp(a.checkpoint)
    cfg=replace(io.Config(**d["config"]),stage="rehearse_coat")
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    info=dict(seed=cfg.seed,parent=a.checkpoint,digest=fp(a.checkpoint),
              inherited=True,updates=0,solves=0,device="cpu",os_input=False,usd=0)
    ck.record(folder/"settings.json",dict(**info,sources=src,at=now()))
    doc=dict(d,config=asdict(cfg),stamp=cfg.stamp(),sources=src,traces=info)
    pt=write(folder,"u000250",doc)
    restored,saved=assembly.load(pt,"cpu")
    assert type(restored) is Coat
    assert ck.differences(model.state_dict(),restored.state_dict())==0.
    for k in ("ctx","scene","stream_position","model","optimizer","scheduler","random"):
        assert ck.differences(saved[k],d[k])==0.,k
    ck.record(folder/"chromatic.json",dict(**info,checkpoint=pt,sha256=fp(pt),verified=True,
              dimensions=restored.dimensions(restored.initial(1))))
    print(pt,"identical inherited weights and live state",flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--checkpoint",required=True)
    cli.add_argument("--name",required=True)
    from coat import revise as run
    run(cli.parse_args())
