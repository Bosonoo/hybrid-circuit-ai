"""Raise the minimum spectral current without changing any learned weight."""
from dataclasses import asdict,replace
from pathlib import Path
import argparse
import inspect
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
import assembly
import checkpoint as ck
import contract as io
from hue import Hue
from page import header
from trainer import now
from visit_full import fp,write
from word_contact import identify


class Margin(Hue):
    def spectral(self,obs,st):
        value,word,ready=self.bias(st)
        rgb=obs.pixels
        enabled=identify(rgb[:,1,:8,:8].flatten(1))&~header(rgb)[:,None]&obs.fresh[:,None]
        gain=((word-.6)*5.).clamp(0.,1.)*enabled*ready
        red,green,blue=rgb.unbind(1)
        axis=red-blue
        keep=((value[:,:,None]*axis.sign()-.8)*5.).clamp(0.,1.)
        delta=.5*axis*gain[:,:,None]*(1.-keep)
        return torch.stack((red-delta,green,blue+delta),1)


@torch.no_grad()
def revise(a):
    assert inspect.getsource(Margin.spectral).replace("-.8)*5.","-.5)*3.")==inspect.getsource(Hue.spectral)
    model,d=assembly.load(a.checkpoint,"cpu")
    assert type(model) is Hue
    src=ck.source()
    for key in ("hue","fit_hue","tight_wave","wave_field","colour","draft","word_contact","paper_window"):
        assert d["sources"][key+".py"]==src[key+".py"],key
    parent=json.loads((ck.locate(a.checkpoint).parent/"pigment.json").read_bytes())
    assert parent["verified"] and parent["sha256"]==fp(a.checkpoint)
    cfg=replace(io.Config(**d["config"]),stage="rehearse_hue_margin")
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    info=dict(seed=cfg.seed,parent=a.checkpoint,digest=fp(a.checkpoint),level=.8,old=.5,
              inherited=True,updates=0,solves=0,device="cpu",os_input=False,usd=0)
    ck.record(folder/"settings.json",dict(**info,sources=src,at=now()))
    doc=dict(d,config=asdict(cfg),stamp=cfg.stamp(),sources=src,traces=info)
    pt=write(folder,"u000250",doc)
    restored,saved=assembly.load(pt,"cpu")
    assert type(restored) is Margin
    assert ck.differences(model.state_dict(),restored.state_dict())==0.
    for k in ("ctx","scene","stream_position","model","optimizer","scheduler","random"):
        assert ck.differences(saved[k],d[k])==0.,k
    ck.record(folder/"margin.json",dict(**info,checkpoint=pt,sha256=fp(pt),verified=True,
              dimensions=restored.dimensions(restored.initial(1))))
    print(pt,"identical inherited weights and live state",flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--checkpoint",required=True)
    cli.add_argument("--name",required=True)
    from hue_margin import revise as verify_and_change
    verify_and_change(cli.parse_args())
