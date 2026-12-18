"""Calibrate projected light, including clipping, without showing a word."""
from dataclasses import asdict,replace
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
import torch.nn.functional as F
import assembly
import checkpoint as ck
import contract as io
from fit_mature import parent_check
from focal import bins,TAPS,WIDTHS
from focal_lab import COUNT,L2
from join_union import neutral
from kernel_view import Kernel,profile
from quiet_ink import QuietInk
from trainer import now
from visit_full import write,fp


TRAIN=17412323
CALIB=256


def solve(lines,k):
    # The height is held at one. Only the horizontal axis is magnified.
    raw=F.interpolate(lines[:,None,None].double(),size=(1,k*8),mode="bicubic",
                align_corners=False)[:,0,0].clamp(0.,1.)
    x=raw[:,bins(k)].transpose(0,1)
    y=lines.double().T[:,:,None]
    gram=x.transpose(1,2) @ x+L2*torch.eye(TAPS,dtype=torch.float64)
    v=torch.linalg.solve(gram,x.transpose(1,2) @ y).squeeze(-1)
    v=v/v.sum(1,keepdim=True)
    return v.float(),float(((x*v[:,None]).sum(2)-lines.T).square().mean().sqrt())


def endpoints(g,marker,k):
    x=torch.rand(CALIB,1,20,24,generator=g)
    x[:,:,:16,4:20]=(marker>0).float()
    amplitude=.12+.74*torch.rand(CALIB,1,1,1,generator=g)
    base=torch.rand(CALIB,1,1,1,generator=g)*(1.-amplitude)
    page=base+x*amplitude
    page[::2]=1.-page[::2]
    profiles=[]
    for method in ("bilinear","bicubic"):
        z=F.interpolate(page,scale_factor=k/16.,mode=method,align_corners=False).clamp(0.,1.)
        y=(k-16)//2
        x0=k//4+y
        values=profile(z[:,:,y:y+16,x0:x0+16])
        values[::2]*=-1.
        profiles.append(values.mean(0))
    out=torch.stack(profiles)
    assert float((out[1]-out[0]).norm())>.001
    return out


def fit(seed,marker):
    g=torch.Generator().manual_seed(TRAIN+seed)
    light=torch.rand(COUNT,128,generator=g)
    response=[solve(light,k) for k in WIDTHS]
    coeff=torch.stack([a for a,b in response])
    marks=torch.stack([endpoints(g,marker,k) for k in WIDTHS])
    return coeff,marks,[b for a,b in response]


@torch.no_grad()
def build(a):
    source=parent_check(a.checkpoint,"phrase.json")
    parent,d=assembly.load(a.checkpoint,"cpu")
    assert d["config"]["stage"]=="rehearse_phrase" and type(parent) is QuietInk
    seed=parent.core.seed
    src=ck.source()
    for k in ("vista","focal","sites","quiet_ink","local_order","optical_links","phase_field",
               "pane_field","page","keystroke"):
        assert src[k+".py"]==d["sources"][k+".py"]
    cfg=replace(io.Config(**d["config"]),stage="rehearse_kernel")
    net=assembly.architecture(cfg.stage)(seed).eval()
    assert type(net) is Kernel
    missing,extra=net.load_state_dict(d["model"],strict=False)
    assert set(missing)=={"curved","profiles"} and not extra
    net.core.refresh()
    coeff,marks,rms=fit(seed,net.marker)
    assert coeff.isfinite().all() and marks.isfinite().all()
    net.curved.copy_(coeff)
    net.profiles.copy_(marks)
    st=net.initial(2)
    assert ck.differences(st,parent.initial(2))==0.
    obs=neutral(st)
    result=net.tick(obs,st)
    gap=ck.differences(result,parent.tick(obs,parent.initial(2)))
    assert gap==0.
    info=dict(seed=seed,stage=cfg.stage,checkpoint_parent=a.checkpoint,source=source["sha256"],
              device="cpu",updates=0,solves=256,glyphs=0,lines=COUNT,marks=CALIB,
              width=TAPS,study=TRAIN+seed,ridge=L2,rms=rms,usd=0,os_input=False)
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    ck.record(folder/"settings.json",dict(**info,at=now(),sources=src,config=asdict(cfg)))
    payload=dict(d,model=net.state_dict(),config=asdict(cfg),stamp=cfg.stamp(),sources=src,traces=info)
    pt=write(folder,"u000600",payload)
    another,x=assembly.load(pt,"cpu")
    assert type(another) is Kernel and ck.differences(payload,x)==0.
    assert ck.differences(another.tick(obs,another.initial(2)),result)==0.
    assert all(torch.equal(t,x["model"][k]) for k,t in d["model"].items())
    dims=net.dimensions(net.initial(1))
    assert dims["additions"]==source["dimensions"]["additions"]+2816
    ck.record(folder/"kernel.json",dict(**info,verified=True,checkpoint=pt,sha256=fp(pt),
         neutral=gap,dimensions=dims))
    print(pt,rms,dims["additions"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--name",required=True)
    build(p.parse_args())
