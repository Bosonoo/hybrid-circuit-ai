"""Prefer agreement extending along two axes, independent of absolute position."""
from dataclasses import asdict,replace
from pathlib import Path
import argparse
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
import torch.nn.functional as F
import assembly
import checkpoint as ck
import contract as io
from gamut import Gamut
from ink_current import Pigment
from page import header
from trainer import now
from visit_full import fp,write
from word_contact import identify


def neighbours(response,cursor):
    axis=torch.arange(response.shape[-1],device=response.device)
    x=(axis-cursor[:,0,None].round()).abs()<=1
    y=(axis-cursor[:,1,None].round()).abs()<=1
    occluded=y[:,:,None]&x[:,None,:]
    # A cursor can hide support for a visible neighbour. It does not
    # become evidence for a swatch if the entire view is empty.
    neighbour=F.pad(response.masked_fill(occluded,1.),(1,1,1,1))
    across=torch.maximum(neighbour[:,1:-1,:-2],neighbour[:,1:-1,2:])
    along=torch.maximum(neighbour[:,:-2,1:-1],neighbour[:,2:,1:-1])
    return torch.minimum(response.masked_fill(occluded,0.),torch.minimum(across,along))


class Well(Gamut):
    def spectral(self,obs,st):
        inherited=Pigment.spectral(self,obs,st)
        rgb=obs.pixels
        _,word,ready=self.bias(st)
        enabled=identify(rgb[:,1,:8,:8].flatten(1))&~header(rgb)[:,None]&obs.fresh[:,None]
        gain=((word-.6)*5.).clamp(0.,1.)*enabled*ready
        response=neighbours(self.compare(self.predict(st),rgb),obs.cursor)
        # The old hand measures the absolute value of one contrast
        # difference. Carry a local spectral agreement on those rails.
        centre=(rgb[:,0]+rgb[:,2])*.5
        mid=centre+response*(.5-centre)
        stimulus=torch.stack((mid+.40*response,rgb[:,1],mid-.40*response),1)
        return inherited+gain[:,:,None,None]*(stimulus-inherited)


@torch.no_grad()
def revise(a):
    model,d=assembly.load(a.checkpoint,"cpu")
    assert type(model) is Gamut
    src=ck.source()
    for key in ("gamut","ink_current","hue","hue_margin","draft","wave_field","tight_wave","contract","colour"):
        assert d["sources"][key+".py"]==src[key+".py"],key
    parent=json.loads((ck.locate(a.checkpoint).parent/"reflectance.json").read_bytes())
    assert parent["verified"] and parent["sha256"]==fp(a.checkpoint)
    cfg=replace(io.Config(**d["config"]),stage="rehearse_well")
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    info=dict(seed=cfg.seed,parent=a.checkpoint,digest=fp(a.checkpoint),
              inherited=True,updates=0,solves=0,device="cpu",os_input=False,usd=0)
    ck.record(folder/"settings.json",dict(**info,sources=src,at=now()))
    doc=dict(d,config=asdict(cfg),stamp=cfg.stamp(),sources=src,traces=info)
    pt=write(folder,"u000250",doc)
    restored,saved=assembly.load(pt,"cpu")
    assert type(restored) is Well
    assert ck.differences(model.state_dict(),restored.state_dict())==0.
    for k in ("ctx","scene","stream_position","model","optimizer","scheduler","random"):
        assert ck.differences(saved[k],d[k])==0.,k
    ck.record(folder/"neighbours.json",dict(**info,checkpoint=pt,sha256=fp(pt),verified=True,
              dimensions=restored.dimensions(restored.initial(1))))
    print(pt,"identical inherited weights and live state",flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--checkpoint",required=True)
    cli.add_argument("--name",required=True)
    from well import revise as run
    run(cli.parse_args())
