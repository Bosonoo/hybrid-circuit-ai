"""Reconstruct the latent aim and compare with optical contact onset.

Recorder precision is finite, so compare predictions to the saved outputs.
Contains privileged target comparisons for development diagnosis only.
"""
from pathlib import Path
import argparse
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import numpy as np
import torch
from torch.nn import functional as F
import assembly
import checkpoint as ck
from duet import IMPEDANCE,clock
from house import LENGTH
from house_grade import references
from steady import gain
from trainer import now
from visit_full import fp


def reconstruct(net,z):
    observed=[e for e in z["examples"] if z["rows"][e["id"]]["legal"]]
    cases=[z["rows"][e["id"]] for e in observed]
    n=len(cases)
    coord=torch.tensor([e["xy"] for e in observed])
    canvas=torch.tensor([e["light"] for e in observed])[:,:,5:6]
    parts=torch.tensor([v["features"][:2] for v in cases])
    feature=F.one_hot(parts,4).float().flatten(1)
    coeff=net.form(feature).reshape(n,LENGTH,4)[:,:,:3]
    where=torch.zeros(n,2)
    time=torch.zeros(n,1)
    diff=torch.diff(coord,dim=1,prepend=coord[:,:1])
    before=F.pad(diff[:,:-1],(0,0,1,0))
    speed=before.norm(dim=2)
    brake=gain(F.pad(speed[:,:-1],(1,0)),speed,net.settle)
    pred=[]
    def evaluate(t):
        return (clock(t,net.spectrum)[:,:,None]*coeff).sum(1)
    for j in range(coord.shape[1]):
        active=canvas[:,j]
        where=(where+before[:,j])*(time>0.)*(active>.5)
        where=where.clamp(-128.,128.)
        lag=(evaluate(time)[:,:2]-where).norm(dim=1,keepdim=True)
        delta=active*.02/(net.interval[1]*(1.+(lag/IMPEDANCE).pow(6)))
        time=(time+delta).clamp(0.,1.)*(active>.5)
        v=evaluate(time)
        pred.append(torch.cat((v[:,2:].sigmoid()*active,
                      (v[:,:2]-where).norm(dim=1,keepdim=True),lag,time),1))
    pred=torch.stack(pred,1).numpy()
    records=[]
    for i,(v,ex) in enumerate(zip(cases,observed,strict=True)):
        if not v["ink"]["anchor"]:
            continue
        body=coord[i].numpy()
        velocity=speed[i].numpy()
        raw=pred[i,:,0]
        expected=raw*brake[i].numpy()
        ref=references(tuple(v["features"]))
        for p,gesture in enumerate(v["ink"]["strokes"]):
            t=gesture["down"]
            if t is None:
                continue
            actual=max(ex["fingers"][t])
            distance=np.linalg.norm(body-np.array(v["ink"]["anchor"])-ref[p][0],axis=1)
            # A delayed edge is assessed on the old trajectory only.
            def safe(j):
                return bool(distance[j-2:j+1].max()<=1.50 and velocity[j-1:j+1].max()<=.30)
            stable=safe(t)
            # Compare raw estimated high pressure for three successive
            # ticks ending here and the same preceding-speed inhibition.
            onset=next((j for j in range(t,t+8) if raw[j-2:j+1].min()>=.65 and expected[j]>=.65),None)
            records.append(dict(seed=z["seed"],origin=z["origin"],id=v["id"],index=p+1,edge=t,
                active=float(canvas[i,t,0]),seen=actual,computed=float(expected[t]),
                gap=abs(float(expected[t])-actual),previous=float(velocity[t-1]),speed=float(velocity[t]),
                next_motion=float(velocity[t+1]),measured=float(distance[t]),stable=stable,
                grade=gesture["stable"],offset=float(pred[i,t,1]),prior_offset=float(pred[i,t,2]),
                prior_two=bool(raw[t-2:t].min()>=.65),
                delay=None if onset is None else onset-t,later=bool(onset is not None and safe(onset)),
                safe_in=next((j-t for j in range(t,t+8) if safe(j)),None)))
    return records


@torch.no_grad()
def run(a):
    rows=[]
    banks=[]
    for i in a.seeds:
        root=ck.private(f"v2steadybase{i}")
        d=json.loads((root/"settings.json").read_bytes())
        assert fp(d["checkpoint"])==d["digest"]
        net,cfg=assembly.load(d["checkpoint"],"cpu")
        for o in d["origins"]:
            p=root/f"two_{o}.json"
            if not p.exists():
                continue
            z=json.loads(p.read_bytes())
            assert z["seed"]==i and o==z["origin"]
            banks.append([i,o,z["frames"]])
            rows.extend(reconstruct(net,z))
    out=ck.private(a.name)
    out.mkdir(exist_ok=False)
    ck.record(out/"onset.json",dict(rows=rows,banks=banks,at=now(),privileged=True,
              sources=ck.source(),usd=0,os_input=False))
    print(len(rows),max(q["gap"] for q in rows),sum(q["later"] for q in rows),
          sum(q["stable"]!=q["grade"] for q in rows))
    print([q for q in rows if not q["grade"]][:3])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    p.add_argument("--seeds",nargs="+",type=int,default=[1,2,3])
    run(p.parse_args())
