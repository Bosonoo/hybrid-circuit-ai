"""Single registered change to the two-stroke internal error field."""
from dataclasses import asdict,replace
from pathlib import Path
import argparse
import sys
import json
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
import assembly
import checkpoint as ck
from content import Content
import contract as io
from duet import D,clock,DURATION,IMPEDANCE
from trainer import now
from visit_full import fp,write


def local(delta):
    return delta*(1.+.45*torch.exp(-delta.square().sum(1,keepdim=True)/8.))


class Fine(Content):
    # Copy Duet.current so older executable checkpoints remain unmodified.
    def current(self,obs,st,active):
        old=st.slow.flatten(1)
        elapsed=old[:,D+5:D+6].clamp(0.,1.)
        total=(old[:,D+3:D+5]+obs.displacement)*(elapsed>0.)*active
        total=total.clamp(-128.,128.)
        coeff=self.coefficients(st)

        def evaluate(p):
            return (clock(p,self.spectrum)[:,:,None]*coeff).sum(1)

        lag=(evaluate(elapsed)[:,:2]-total).norm(dim=1,keepdim=True)
        change=obs.elapsed[:,None]/(DURATION*(1.+(lag/IMPEDANCE).pow(6)))
        stage=(elapsed+change).clamp(0.,1.)*active
        if self.freeze_track:
            stage=stage*0.
        predicted=evaluate(stage)
        correction=0. if self.cut_motion else self.return_gain[1]
        error=self.return_gain[0]*predicted[:,:2]+correction*total
        projected=obs.cursor+local(error)
        point=(3.-(self.strip-projected[:,:,None]).abs()).clamp(0.,1.)
        pulse=point[:,1,:,None]*point[:,0,None,:]*active[:,:,None]
        if self.cut_field:
            pulse=pulse*0.
        pressure=predicted[:,2:3].sigmoid()*active
        return pulse,pressure,total,stage


@torch.no_grad()
def revise(a):
    model,d=assembly.load(a.checkpoint,"cpu")
    assert type(model) is Content and d["config"]["stage"]=="rehearse_content"
    src=ck.source()
    for key in ("content","agreement","duet","fit_content","paint_proof","surround","coat","well","gamut","ink_current","hue","hue_margin","draft","wave_field","tight_wave","contract","colour"):
        assert d["sources"][key+".py"]==src[key+".py"],key
    parent=json.loads((ck.locate(a.checkpoint).parent/"content_fit.json").read_bytes())
    assert parent["verified"] and parent["sha256"]==fp(a.checkpoint)
    cfg=replace(io.Config(**d["config"]),stage="rehearse_fine")
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    info=dict(seed=cfg.seed,parent=a.checkpoint,digest=fp(a.checkpoint),
              inherited=True,updates=0,solves=0,device="cpu",os_input=False,usd=0)
    ck.record(folder/"settings.json",dict(**info,sources=src,at=now()))
    doc=dict(d,config=asdict(cfg),stamp=cfg.stamp(),sources=src,traces=info)
    pt=write(folder,"u000250",doc)
    restored,saved=assembly.load(pt,"cpu")
    assert type(restored) is Fine
    assert ck.differences(model.state_dict(),restored.state_dict())==0.
    for k in ("ctx","scene","stream_position","model","optimizer","scheduler","random"):
        assert ck.differences(saved[k],d[k])==0.,k
    ck.record(folder/"fine.json",dict(**info,checkpoint=pt,sha256=fp(pt),verified=True,
              dimensions=restored.dimensions(restored.initial(1))))
    print(pt,"identical inherited weights and live state",flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--checkpoint",required=True)
    cli.add_argument("--name",required=True)
    from fine import revise as run
    run(cli.parse_args())
