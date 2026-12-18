"""Change only the speed practice set, retaining the same two coefficients."""
from dataclasses import asdict,replace
from pathlib import Path
import argparse
import json
import math
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import numpy as np
import torch
import assembly
import checkpoint as ck
import contract as io
from fit_mature import parent_check
from fit_steady import audit,estimate,L2
from lead import Lead
from steady import gain
from trainer import now
from visit_full import write,fp


TRAIN=16511881
BLIND=16531889
LIMIT=.30
INTERVALS=((0.,.24),(.24,.30),(.30,.36),(.36,6.))


def pair(peak,rng):
    v=np.column_stack((peak,peak*rng.random(len(peak))))
    flip=rng.random(len(v))<.5
    v[flip]=v[flip,::-1]
    return torch.from_numpy(v)


def lessons(seed):
    rng=np.random.default_rng(TRAIN+seed)
    n=2048
    maximum=(rng.permutation(n)+rng.random(n))*(.60/n)
    v=pair(maximum,rng)
    return v,(v.amax(1)<=LIMIT).double()


def measure(seed,co):
    rng=np.random.default_rng(BLIND+seed)
    v=torch.cat([pair(rng.uniform(a,b,2048),rng) for a,b in INTERVALS])
    peak=v.amax(1)
    response=gain(v[:,0].float(),v[:,1].float(),co)
    on=response>=.65
    windows=[]
    for lo,hi in INTERVALS:
        active=(peak>=lo)&(peak<hi)
        windows.append(dict(lo=lo,hi=hi,n=int(active.sum()),accepted=int((on&active).sum())))
    at=float((co[0]+co[1]*LIMIT).sigmoid())
    crossing=(math.log(.65/.35)-float(co[0]))/float(co[1])
    false=int(((peak>LIMIT)&on).sum())
    missed=int(((peak<=LIMIT)&~on).sum())
    valid=float(on[peak<=LIMIT].double().mean())
    regular=float(on[peak<=.27].double().mean())
    earlier=audit(seed,co,True)
    return dict(coeff=co.tolist(),early=false,withheld=missed,bands=windows,
        n=len(v),valid=valid,regular=regular,crossing=crossing,at_limit=at,
        earlier=earlier,passed=bool(co[1]<0 and at<.65 and earlier["complete"]==earlier["n"]
                         and not false and valid>=.90 and regular>=.99))


def symptom(old,new):
    path=ck.private("v2midrejoin2devjoin")/"join_15351529.json"
    z=json.loads(path.read_bytes())
    x=next(v for v in z["examples"] if v["id"]==8)
    y=z["rows"][8]
    k=y["ink"]["down"][0]
    assert y["first"]=="ink_reentry" and x["arm"]=="change"
    speeds=torch.tensor(x["speed"][k-1:k+1])
    pressure=float(x["fingers"][k][0])
    def value(c):
        return float(gain(*speeds.unbind(),c))
    # This ratio holds prior electrical activity fixed. After a missed
    # press the device, retina and subsequent trajectory could all differ.
    horizon=pressure*value(new)/value(old)
    return dict(panel=z["origin"],layout=8,tick=k,measured=speeds.tolist(),original=pressure,
             old_gain=value(old),new_gain=value(new),estimate=horizon,block=horizon<.65)


@torch.no_grad()
def assemble(a):
    record=parent_check(a.checkpoint,"lead.json")
    parent,d=assembly.load(a.checkpoint,"cpu")
    assert type(parent) is Lead and d["config"]["stage"]=="rehearse_lead"
    seed=parent.core.seed
    assert parent.settle.tolist()==record["coeff"]
    source=ck.source()
    for k in ("lead","rejoin","mature","steady","fit_steady","pending","two_paint","contract","duet","fine"):
        assert source[k+".py"]==d["sources"][k+".py"]
    cfg=replace(io.Config(**d["config"]),stage="rehearse_range")
    net=assembly.architecture(cfg.stage)(seed).eval()
    assert type(net) is Lead
    net.load_state_dict(parent.state_dict(),strict=True)
    net.core.refresh()
    v,y=lessons(seed)
    co=estimate(v,y)
    assert torch.isfinite(co).all()
    net.settle.copy_(co)
    pressure={}
    for kind,weights in (("lead",parent.settle),("range",net.settle)):
        pressure[kind]=measure(seed,weights)
    diagnosed=symptom(parent.settle,net.settle) if seed==2 else None
    initial=net.initial(2)
    assert ck.differences(initial,parent.initial(2))==0.
    neutral=io.Observation(torch.ones(2,3,128,128)*.5,torch.full((2,2),56.),torch.zeros(2,2),
         initial.held[:,:3],initial.held[:,3:],torch.full((2,),.02),torch.zeros(2),
         torch.ones(2,dtype=torch.bool))
    result=net.tick(neutral,initial)
    gap=ck.differences(result,parent.tick(neutral,parent.initial(2)))
    assert gap==0.
    out=ck.private(a.name)
    out.mkdir(exist_ok=False)
    info=dict(seed=seed,stage=cfg.stage,checkpoint_parent=a.checkpoint,source=record["sha256"],
              updates=0,solves=1,coeff=net.settle.tolist(),training=TRAIN+seed,held=BLIND+seed,
              l2=L2,iterations=24,n=len(y),device="cpu",os_input=False,usd=0)
    ck.record(out/"settings.json",dict(**info,at=now(),sources=source,config=asdict(cfg)))
    payload=dict(d,model=net.state_dict(),config=asdict(cfg),stamp=cfg.stamp(),sources=source,traces=info)
    pt=write(out,"u000600",payload)
    restored,x=assembly.load(pt,"cpu")
    assert type(restored) is Lead and ck.differences(payload,x)==0.
    assert ck.differences(restored.tick(neutral,restored.initial(2)),result)==0.
    changes=[k for k,t in d["model"].items() if not torch.equal(t,x["model"][k])]
    assert changes==["settle"]
    ck.record(out/"range.json",dict(**info,verified=True,checkpoint=pt,sha256=fp(pt),
         neutral=gap,dimensions=restored.dimensions(restored.initial(1)),measures=pressure,symptom=diagnosed))
    print(pt,"early",pressure["lead"]["early"],pressure["range"]["early"],
          "held back",pressure["range"]["withheld"],pressure["range"]["passed"],diagnosed,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name",required=True)
    p.add_argument("--checkpoint",required=True)
    assemble(p.parse_args())
