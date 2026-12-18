"""Isolated optical controls. Save both without changing an inherited weight."""
from dataclasses import asdict,replace
from pathlib import Path
import json
import argparse
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
import alias_school as words
import assembly
import checkpoint as ck
from chipview import Hush,Spread,energy
import contract as io
from house import Gallery
from paper_window import Pad
from trainer import now
from visit_full import fp,write
import word_world
import world

TRAIN=14831267


def train(model,seed):
    pad=Pad("cpu")
    names=words.invented(seed,128,"train")
    lines=[words.SHOW[j%4].format(v) for j,v in enumerate(names)]
    # Only the light at the designated aperture contributes to fitting.
    seen=word_world.sheet(pad,lines,seed).frame[:,None].expand(-1,3,-1,-1)
    unseen=world.make(seed+613,[world.COLD,world.EMPTY]*64,"cpu")
    clear=world.picture(unseen,torch.zeros_like(unseen.kind),io.rest(unseen.start)).pixels
    pattern,rms2=energy(seen)
    _,values,right=torch.linalg.svd(pattern.double(),full_matrices=False)
    model.inhibit.copy_(right[0].float())
    return dict(n=len(lines),unmarked=len(clear),coefficients=16,match=.75,rms=.02,
            min_rms=float(rms2.min().sqrt()),components=values[:2].tolist(),
            true=int(model.quiet(seen).sum()),false=int(model.quiet(clear).sum()),
            directions=1,privileged="reading vs ordinary",fit="centred unit first component")


@torch.no_grad()
def fit(a):
    parent,d=assembly.load(a.checkpoint,"cpu")
    assert type(parent) is Gallery
    source=ck.source()
    for k in ("house","assent","alias_memory","prism","twin","weave","duet","desk","fine",
              "paperlight","flow","rimlight","word_contact","contract","rearm","sensor","shared_peak"):
        assert d["sources"][k+".py"]==source[k+".py"],k
    proof=json.loads((ck.locate(a.checkpoint).parent/"gallery.json").read_bytes())
    assert proof["verified"] and fp(a.checkpoint)==proof["sha256"]
    seed=parent.core.seed
    cls=Hush if a.arm=="hush" else Spread
    model=cls(seed).eval()
    missing,extra=model.load_state_dict(parent.state_dict(),strict=False)
    assert missing==(["inhibit"] if cls is Hush else []) and not extra,(missing,extra)
    model.core.refresh()
    cfg=replace(io.Config(**d["config"]),stage="rehearse_"+a.arm)
    root=ck.private(a.name)
    root.mkdir(exist_ok=False)
    info=dict(parent=a.checkpoint,digest=fp(a.checkpoint),seed=seed,origin=TRAIN+seed,arm=a.arm,
         os_input=False,device="cpu",solves=int(cls is Hush),updates=0,usd=0)
    ck.record(root/"settings.json",dict(**info,config=asdict(cfg),sources=source,at=now()))
    stats=train(model,TRAIN+seed) if cls is Hush else dict(n=0,coefficients=0)
    obj=dict(d,config=asdict(cfg),stamp=cfg.stamp(),model=model.state_dict(),sources=source,traces=info)
    pt=write(root,"u000250",obj)
    restored,result=assembly.load(pt,"cpu")
    assert type(restored) is cls
    for k in ("ctx","model","random","optimizer","scheduler","scene","stream_position"):
        assert ck.differences(result[k],obj[k])==0.,k
    for k,v in parent.state_dict().items():
        assert torch.equal(v,result["model"][k]),k
    dims=model.dimensions(model.initial(1))
    ck.record(root/"chip.json",dict(**info,checkpoint=pt,sha256=fp(pt),dimensions=dims,verified=True,
              practice=stats))
    print(pt,stats,dims,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--name",required=True)
    p.add_argument("--arm",choices=("spread","hush"),required=True)
    fit(p.parse_args())
