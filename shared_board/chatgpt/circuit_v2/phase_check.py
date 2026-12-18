"""Sensitivity of the previous motion integral to a sustained optical drive.

This removes motor lag and the body, which can only slow the update
relative to the no-lag case. An algebraic bound, no scored visit.
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import argparse
import json

import assembly
import checkpoint as ck
from duet import DURATION
from trainer import now


def limit(q,steps=220):
    p=s=t=0.
    first=None
    for k in range(steps):
        p=min(1.,p+.02/DURATION)*q
        s=(s+1.)*q
        t=min(1.,t+q*.02/DURATION)
        if first is None and p>=.5:
            first=k+1
    return dict(drive=q,ticks=steps,prior=p,first_half=first,physical_units=steps,
                retained_units=s,scaled_time=t)


def run(name):
    dest=ck.private(name)
    dest.mkdir(exist_ok=False)
    table=[limit(q) for q in (.8,.9,.98,.995,1.)]
    weights=[]
    for i in (1,2,3):
        for stage in ("cross","studio"):
            ckpt=f"v2{stage}{i}/u000250.pt"
            net,_=assembly.load(ckpt,"cpu")
            z=net.surroundings.weight.detach()[3]
            weights.append(dict(checkpoint=ckpt,receipt=float(z[-1]),other_norm=float(z[:-1].norm()),
                               maximum=float(z[:-1].abs().max())))
    ck.record(dest/"phase_check.json",dict(at=now(),algebra=True,os_input=False,usd=0,
             inputs=weights,examples=table,duration=DURATION))
    print([(t["drive"],round(t["prior"],4),round(t["retained_units"],1)) for t in table],flush=True)
    print([(round(w["receipt"],3),round(w["other_norm"],3)) for w in weights])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    run(p.parse_args().name)
