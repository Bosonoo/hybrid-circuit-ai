"""Do not treat a hidden opposed sample as a gap in the background."""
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
from desk import Desk,compare,currents,stimulus
from flow import Flow
from paperlight import Studio,isolated
from trainer import now
from visit_full import fp,write
from well import neighbours


def conservative(response,cursor):
    grid=torch.arange(response.shape[-1],device=response.device)
    mask=(grid-cursor.round()[:,:,None]).abs()<=1
    shadow=mask[:,1,:,None]&mask[:,0,None,:]
    # Increase the opponent, but never increase central agreement.
    return isolated(response.masked_fill(shadow,1.)).masked_fill(shadow,0.)


class ShadeWell(Studio):
    def spectral(self,obs,st):
        normal=super(Desk,self).spectral(obs,st)
        rgb=obs.pixels
        mix,_,icon,tool,palette,canvas,_,_=currents(st)
        w=self.filters.flip(0) if self.scramble else self.filters
        maps=compare(rgb,w)
        a,b=maps[:,0],maps[:,1]
        response=self.compare(self.predict(st),rgb)
        colour=neighbours(conservative(response,obs.cursor),obs.cursor)
        power=(a*icon[:,:,None]+b*tool[:,:,None]+colour*palette[:,:,None]).clamp(0.,1.)
        # The actual frame contains the pointer. Keep the tiny occlusion.
        x=self.strip-obs.cursor[:,0,None].round()
        y=self.strip-obs.cursor[:,1,None].round()
        hide=(x[:,None,:].abs()<=1)&(y[:,:,None].abs()<=1)
        power=power.masked_fill(hide,0.)
        field=stimulus(rgb,power)
        return normal+mix[:,:,None,None]*(field-normal)


class Lumen(ShadeWell,Flow):
    """Only the two independent physical changes, sharing the Studio parent."""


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
    cfg=replace(io.Config(**d["config"]),stage="rehearse_"+a.arm)
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    info=dict(seed=seed,parent=a.checkpoint,digest=fp(a.checkpoint),device="cpu",arm=a.arm,
              solves=0,updates=0,os_input=False,usd=0)
    ck.record(folder/"settings.json",dict(**info,at=now(),sources=src,config=asdict(cfg)))
    obj=dict(d,config=asdict(cfg),stamp=cfg.stamp(),sources=src,traces=info)
    pt=write(folder,"u000250",obj)
    restored,saved=assembly.load(pt,"cpu")
    assert type(restored) is (Lumen if a.arm=="lumen" else ShadeWell)
    for k in ("ctx","scene","stream_position","optimizer","scheduler","random","model"):
        assert ck.differences(saved[k],d[k])==0.,k
    ck.record(folder/"rimlight.json",dict(**info,checkpoint=pt,sha256=fp(pt),verified=True,
              dimensions=restored.dimensions(restored.initial(1))))
    print(pt,"inherited weights and state verified",flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--checkpoint",required=True)
    cli.add_argument("--name",required=True)
    cli.add_argument("--arm",choices=("shadewell","lumen"),required=True)
    from rimlight import revise as run
    run(cli.parse_args())
