"""A local contrast fallback for the learned pigment current.

It has no access to theme, palette, lesson, cursor target or the grader.
"""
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
from coat import Coat,attenuate
import contract as io
from ink_current import Pigment
from page import header
from trainer import now
from visit_full import fp,write
from well import neighbours
from word_contact import identify


def local_pigment(rgb,value):
    r,g,b=rgb.unbind(1)
    h=F.pad(g,(8,8,8,8),mode="replicate")
    near=.25*(h[:,:-16,8:-8]+h[:,16:,8:-8]+h[:,8:-8,:-16]+h[:,8:-8,16:])
    close=torch.maximum((g-near).abs(),torch.minimum((r-near).abs(),(b-near).abs()))
    quiet=((.05-close)/.03).clamp(0.,1.)
    axis=r-b
    power=((axis.abs()-.25)/.10).clamp(0.,1.)
    match=((value[:,:,None]*axis.sign()-.8)*5.).clamp(0.,1.)
    return quiet*power*match


def spectrum(net,obs,st):
    # Preserve the existing retinal gain, self-ink and spatial support.
    # Only the single pixel response gains the competing contrast term.
    inherited=Pigment.spectral(net,obs,st)
    rgb=obs.pixels
    value,word,ready=net.bias(st)
    enabled=identify(rgb[:,1,:8,:8].flatten(1))&~header(rgb)[:,None]&obs.fresh[:,None]
    gain=((word-.6)*5.).clamp(0.,1.)*enabled*ready
    expected=net.predict(st)
    evidence=torch.maximum(net.compare(expected,rgb),local_pigment(rgb,value))
    response=neighbours(evidence,obs.cursor)
    centre=(rgb[:,0]+rgb[:,2])*.5
    mid=centre+response*(.5-centre)
    stimulus=torch.stack((mid+.40*response,rgb[:,1],mid-.40*response),1)
    light=inherited+gain[:,:,None,None]*(stimulus-inherited)
    draw,_=net.focus(obs,st)
    return attenuate(light,obs.pixels,expected,draw)


class Surround(Coat):
    def spectral(self,obs,st):
        return spectrum(self,obs,st)


@torch.no_grad()
def revise(a):
    model,d=assembly.load(a.checkpoint,"cpu")
    assert type(model) is Coat and d["config"]["stage"]=="rehearse_concord"
    src=ck.source()
    for key in ("coat","well","gamut","ink_current","hue","hue_margin","draft","wave_field","tight_wave","contract","colour"):
        assert d["sources"][key+".py"]==src[key+".py"],key
    parent=json.loads((ck.locate(a.checkpoint).parent/"concord.json").read_bytes())
    assert parent["verified"] and parent["sha256"]==fp(a.checkpoint)
    cfg=replace(io.Config(**d["config"]),stage="rehearse_surround")
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    info=dict(seed=cfg.seed,parent=a.checkpoint,digest=fp(a.checkpoint),
              inherited=True,updates=0,solves=0,device="cpu",os_input=False,usd=0)
    ck.record(folder/"settings.json",dict(**info,sources=src,at=now()))
    doc=dict(d,config=asdict(cfg),stamp=cfg.stamp(),sources=src,traces=info)
    pt=write(folder,"u000250",doc)
    restored,saved=assembly.load(pt,"cpu")
    assert type(restored) is Surround
    assert ck.differences(model.state_dict(),restored.state_dict())==0.
    for k in ("ctx","scene","stream_position","model","optimizer","scheduler","random"):
        assert ck.differences(saved[k],d[k])==0.,k
    ck.record(folder/"surround.json",dict(**info,checkpoint=pt,sha256=fp(pt),verified=True,
              dimensions=restored.dimensions(restored.initial(1))))
    print(pt,"identical inherited weights and live state",flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--checkpoint",required=True)
    cli.add_argument("--name",required=True)
    from surround import revise as run
    run(cli.parse_args())
