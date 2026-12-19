"""Isolate the launch contacts on emitted light. No body or focus policy."""
import argparse
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import assembly
import atlas_test as atlas
import checkpoint as ck
import dial
import dial_world as w
import glance
from fit_mature import parent_check
from trainer import now


PROBES=(23400011,23450057)
CASES=("valid","absent","duplicate","no_border","two_borders")
MINIMUM=.65


def probe(light,net):
    simple=dial.spatial(*dial.contacts(light,net.filters))
    thin=light.new_full((len(light),3,glance.HEIGHT,128),.5)
    y=dial.ROW-(128-glance.HEIGHT)
    thin[:,:,y:y+dial.SIDE]=light
    maps=glance.maps(thin,net.filters)
    full=glance.spatial(*maps)
    return simple,full


def label(curr):
    tab,enter=(z>=MINIMUM for z in curr[1:])
    return 1+int(enter) if tab or enter else 0


def sample(net,cards):
    n=len(cards.start)
    cases=[]
    for focus in range(4):
        pointer=torch.full_like(cards.start,focus)
        image=w.paint(cards,pointer)
        measurements={}
        for tag in ("fixed","spatial"):
            measurements[tag]=[]
        for part in torch.split(image,16):
            first,second=probe(part,net)
            for tag,values in zip(measurements,(first,second),strict=True):
                currents=dial.voltage(values,net.dial).tolist()
                for x,y in zip(values.tolist(),currents,strict=True):
                    measurements[tag].append(dict(features=x,currents=y,edge=label(y)))
        for i in range(n):
            target=int(cards.aim[i])
            cases.append(dict(i=i,focus=focus,initial=int(cards.start[i]),target=target,mode=int(cards.mode[i]),
                   wanted=0 if target<0 else 1+int(target==focus),**{k:v[i] for k,v in measurements.items()}))
    return cases


def suites():
    for index in range(atlas.COUNT):
        yield "atlas"+str(index),atlas.FIRST+atlas.STEP*index+500608,False,0,8
    for origin in PROBES:
        for dim in (False,True):
            for i,case in enumerate(CASES):
                key="-".join([str(origin),"dim" if dim else "normal",case])
                yield key,origin,dim,i,128


@torch.no_grad()
def run(opts):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    path=ck.private(opts.name)
    path.mkdir(exist_ok=False)
    m=opts.model
    assert m in ("greet",)
    net,_=assembly.load(opts.checkpoint,"cpu")
    d=parent_check(opts.checkpoint,m+".json")
    assert d["seed"]==net.core.seed and d["verified"]
    data=dict(seed=d["seed"],sha256=d["sha256"],checkpoint=opts.checkpoint,model=m,
               os_input=False,device="cpu",updates=0,usd=0.,minimum=MINIMUM)
    ck.record(path/"settings.json",dict(**data,at=now(),sources=ck.source()))
    started=time.perf_counter()
    reports={}
    for key,origin,dim,kind,n in suites():
        cards=w.make(origin,n,hard=dim,force=kind)
        rows=sample(net,cards)
        ck.record(path/(key+".json"),dict(key=key,origin=origin,dim=dim,mode=kind,n=n,rows=rows))
        reports[key]={k:sum(r[k]["edge"]!=r["wanted"] for r in rows) for k in ("fixed","spatial")}
    ck.record(path/"outline.json",dict(**data,scores=reports,seconds=time.perf_counter()-started))
    print(d["seed"],len(reports),reports["atlas1"],reports[str(PROBES[0])+"-dim-valid"])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--name",required=True)
    p.add_argument("--model",default="greet")
    run(p.parse_args())
