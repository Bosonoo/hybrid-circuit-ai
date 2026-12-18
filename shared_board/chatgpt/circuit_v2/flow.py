"""The FINE stroke integrator with conservation under weak visual drive.

The same analogue current scales incoming clock increments. It does not
decay earlier elapsed time or completed physical travel at each step.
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
from duet import D,clock,DURATION,IMPEDANCE
from fine import local
from paperlight import Studio
from trainer import now
from visit_full import fp,write


class Flow(Studio):
    def current(self,obs,st,active):
        old=st.slow.flatten(1)
        elapsed=old[:,D+5:D+6].clamp(0.,1.)
        engaged=active>.5
        total=(old[:,D+3:D+5]+obs.displacement)*(elapsed>0.)*engaged
        total=total.clamp(-128.,128.)
        coeff=self.coefficients(st)

        def evaluate(p):
            return (clock(p,self.spectrum)[:,:,None]*coeff).sum(1)

        lag=(evaluate(elapsed)[:,:2]-total).norm(dim=1,keepdim=True)
        change=active*obs.elapsed[:,None]/(DURATION*(1.+(lag/IMPEDANCE).pow(6)))
        stage=(elapsed+change).clamp(0.,1.)*engaged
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
    parent,d=assembly.load(a.checkpoint,"cpu")
    assert type(parent) is Studio
    src=ck.source()
    for k in ("desk","rearm","mini_windows","fit_desk","fit_draft","duet","content",
              "fine","paint_proof","contract","desk_test","desk_grade","desk_ui","paperlight"):
        assert src[k+".py"]==d["sources"][k+".py"],k
    base=json.loads((ck.locate(a.checkpoint).parent/"illumination.json").read_bytes())
    assert base["verified"] and fp(a.checkpoint)==base["sha256"]
    seed=parent.core.seed
    cfg=replace(io.Config(**d["config"]),stage="rehearse_flow")
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    info=dict(seed=seed,parent=a.checkpoint,digest=fp(a.checkpoint),device="cpu",arm="flow",
              solves=0,updates=0,os_input=False,usd=0)
    ck.record(folder/"settings.json",dict(**info,at=now(),sources=src,config=asdict(cfg)))
    obj=dict(d,config=asdict(cfg),stamp=cfg.stamp(),sources=src,traces=info)
    pt=write(folder,"u000250",obj)
    restored,saved=assembly.load(pt,"cpu")
    assert type(restored) is Flow
    for k in ("ctx","scene","stream_position","optimizer","scheduler","random","model"):
        assert ck.differences(saved[k],d[k])==0.,k
    ck.record(folder/"flow.json",dict(**info,checkpoint=pt,sha256=fp(pt),verified=True,
              dimensions=restored.dimensions(restored.initial(1))))
    print(pt,"inherited weights and state verified",flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--checkpoint",required=True)
    cli.add_argument("--name",required=True)
    from flow import revise as run
    run(cli.parse_args())
