"""V2WORDR. Remove the ability of a resting bias to stand for an instruction."""
import argparse
from dataclasses import replace,asdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch

import assembly
import checkpoint as ck
import contract as io
from page import header
from trainer import now
from visit_full import write
from word_contact import Instructions,WordEye,unpack,identify


class EvidenceEye(WordEye):
    def sample(self,obs,prev):
        p,v=super().sample(obs,prev)
        strength=unpack(prev)[0].square().sum(1,keepdim=True).clamp_max(1.)
        marked=identify(p.local[:,5,0].flatten(1))&~header(obs.pixels)[:,None]
        gain=torch.where(marked,strength,torch.ones_like(strength))
        optical=torch.cat((p.optical[:,:32],p.optical[:,32:96]*gain,p.optical[:,96:]),1)
        return p._replace(optical=optical),v


class Evidence(Instructions):
    def __init__(self,seed):
        super().__init__(seed)
        self.retina=EvidenceEye()


def revise(item,name,cls=Evidence,parent=Instructions,stage="rehearse_power",
           description="Power the visual direction by the stored current"):
    old,d=assembly.load(item,"cpu")
    assert type(old) is parent
    seed=old.core.seed
    net=cls(seed).eval()
    net.load_state_dict(old.state_dict(),strict=True)
    net.core.refresh()
    cfg=replace(io.Config(**d["config"]),stage=stage)
    step=d["step"]
    assert ck.position(cfg,step)==d["stream_position"]
    directory=ck.private(name)
    directory.mkdir(exist_ok=False)
    src=ck.source()
    data=dict(d,stamp=cfg.stamp(),config=asdict(cfg),sources=src,traces=dict(
              parent=item,parent_traces=d["traces"],change=description))
    pt=write(directory,f"u{step:06}",data)
    restored,q=assembly.load(pt,"cpu")
    for key in ("model","ctx","scene","scheduler","optimizer","random","stream_position"):
        assert ck.differences(q[key],d[key])==0
    assert ck.differences(restored.state_dict(),net.state_dict())==0
    ck.record(directory/"calibration.json",dict(seed=seed,stage=stage,step=step,checkpoint=pt,
        parent=item,updates=0,verified=True,fit=dict(learned=0,active=description),sources=src,
        dimensions=net.dimensions(net.initial(1)),at=now(),usd=0))
    print(pt,description,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    p.add_argument("--checkpoint",required=True)
    a=p.parse_args()
    revise(a.checkpoint,a.name)
