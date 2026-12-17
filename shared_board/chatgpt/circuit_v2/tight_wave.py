"""V2WAVER. Fixed change of a single spatial scale. No weights re-fit."""
import argparse
import inspect
import json
from dataclasses import asdict,replace
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch

import assembly
import checkpoint as ck
import contract as io
from trainer import now
from visit_full import write,fp
from wave_field import Wave,basis,TERMS,SPEED,SCALE,D,unpack,LAG

SHORT=LAG*.5


class Tight(Wave):
    def wave_drive(self,obs,st,gain,line,travelled):
        x=unpack(st.retina)[0]
        w=self.retina.field(x)
        gate=((w[:,:1]-.6)*5.).clamp(0.,1.)
        size=SCALE*w[:,5:6].clamp(.25,1.25)
        length=(size*4.*w[:,6:7]).clamp(8.,180.)
        coupling=w[:,7:].reshape(len(x),TERMS,2)
        phase=st.slow.flatten(1)[:,D+2:D+3].clamp(0.,1.)
        def response(at):
            return size*(basis(at,self.rates)[:,:,None]*coupling).sum(1)
        error=(response(phase)-travelled).norm(dim=1,keepdim=True)
        impedance=0. if self.cut_lag else (error/SHORT).pow(6)
        current=(SPEED*obs.elapsed[:,None])/(length*(1.+impedance))
        level=(phase+current).clamp(0.,1.)*obs.buttons[:,:1]*gain*gate
        if self.freeze_phase:
            level=level*0.
        bend=response(level)
        return line+gate*(bend-line),level


@torch.no_grad()
def revise(a):
    # Fail closed if the parent law changes.
    assert inspect.getsource(Tight.wave_drive).replace("error/SHORT","error/LAG")==inspect.getsource(Wave.wave_drive)
    model,d=assembly.load(a.checkpoint,"cpu")
    assert type(model) is Wave and fp(d["traces"]["parent"])==d["traces"]["digest"]
    src=ck.source()
    for key in ("wave_field","wave_school","fit_wave","draft","refocus","fit_draft","word_world","ink_board"):
        assert d["sources"][key+".py"]==src[key+".py"],key
    parent=json.loads((ck.locate(a.checkpoint).parent/"school.json").read_text())
    assert parent["verified"] and parent["digest"]==fp(a.checkpoint)
    cfg=replace(io.Config(**d["config"]),stage="rehearse_wave_tight")
    folded=Tight(cfg.seed).eval()
    folded.load_state_dict(model.state_dict(),strict=True)
    folded.core.refresh()
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    info=dict(seed=cfg.seed,parent=a.checkpoint,digest=fp(a.checkpoint),scale=SHORT,old=LAG,
              inherited=True,updates=0,solves=0,device="cpu",os_input=False,usd=0)
    ck.record(folder/"settings.json",dict(**info,sources=src,at=now()))
    doc=dict(d,config=asdict(cfg),stamp=cfg.stamp(),sources=src,traces=info)
    pt=write(folder,"u000250",doc)
    restored,saved=assembly.load(pt,"cpu")
    assert type(restored) is Tight
    assert ck.differences(model.state_dict(),restored.state_dict())==0.
    for k in ("ctx","scene","stream_position","model","optimizer","scheduler","random"):
        assert ck.differences(saved[k],d[k])==0.,k
    ck.record(folder/"scale.json",dict(**info,checkpoint=pt,sha256=fp(pt),verified=True,
              dimensions=restored.dimensions(restored.initial(1))))
    print(pt,SHORT,"identical inherited weights and live state",flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--checkpoint",required=True)
    cli.add_argument("--name",required=True)
    from tight_wave import revise as run
    run(cli.parse_args())
