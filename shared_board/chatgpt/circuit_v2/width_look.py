"""Static measurements on the final distinct pointer positions of saved trials."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
from torch.nn import functional as F
from alias_run import proof
import assembly
import checkpoint as ck
from desk import rough,responsive
import mini_windows as ui
from trainer import now
from visit_full import fp
from width import EDGE,LENGTH,spatial
import width_world as lab


def positions(trace):
    # Stored locations follow the applied action, so look one step back.
    seen=set()
    answer=[]
    for t in reversed(range(1,len(trace["windows"]))):
        if trace["windows"][t]!=ui.TOOLS:
            continue
        x,y=map(round,trace["xy"][t-1])
        z=trace["fingers"][t-1]
        if (x,y,z) in seen:
            continue
        answer.append((t,x,y,z))
        seen.add((x,y,z))
        if len(answer)==24:
            break
    return answer[::-1]


def measure(net,image,key,history):
    batch=image.float()[None].expand(1+len(history),-1,-1,-1).clone()/255.
    for k,(_,x,y,z) in enumerate(history,1):
        batch[k,:,y-1:y+2,x-1:x+2]=.65 if z else .98
    profile=key[None].expand(len(batch),-1).contiguous()
    field=spatial(batch,profile)
    visible=field.flatten(1).sum(1)
    x=batch[:,0:1]-batch[:,2:3]
    total=F.avg_pool2d(x.square(),EDGE,1,5)*LENGTH
    sim=F.conv2d(x,key.reshape(1,1,EDGE,EDGE),padding=5).abs()/total.sqrt().clamp_min(.5)
    flat=sim.flatten(1)
    peak,idx=flat.max(1)
    repeat=((sim>=.83)&(sim>=F.max_pool2d(sim,9,1,4))).flatten(1).sum(1)
    signals=responsive(net.surroundings(rough(batch)))
    return [dict(tick=t,x=x,y=y,button=z,area=int(visible[k]),score=float(peak[k]),
            centre=[int(idx[k]%128),int(idx[k]//128)],peaks=int(repeat[k]),
            window=float(signals[k,1]),rivals=float(signals[k,[0,2,3]].max()))
            for k,(t,x,y,z) in enumerate([(-1,-1,-1,0),*history])]


@torch.no_grad()
def run(a):
    root=ck.private(a.name)
    root.mkdir(exist_ok=False)
    ck.record(root/"settings.json",dict(at=now(),sources=ck.source(),runs=a.runs,device="cpu",
              os_input=False,usd=0,diagnostic=True,history=24))
    records=[]
    for run in a.runs:
        loc=ck.private(run)
        cfg=json.loads((loc/"settings.json").read_bytes())
        assert fp(cfg["checkpoint"])==cfg["digest"]
        net,_=assembly.load(cfg["checkpoint"],"cpu")
        for f in sorted(loc.glob("tools_*.json")):
            data=json.loads(f.read_bytes())
            if data["arm"] not in ("base","reverse","exchange","duplicate","absent","transfer"):
                continue
            n=cfg["layouts"]
            o,k=data["origin"],data["arm"]
            h=lab.instructions(o,n,k=="transfer")
            board,chart,ideal=lab.table(o,h["mix"],k,"cpu")
            assert proof(board.frames)==data["frames"] and proof(chart)==data["lesson"]
            if k=="exchange":
                ideal=ideal.flip(1)
            for trace in data["examples"]:
                i=trace["i"]
                claim=data["rows"][i]
                hist=positions(trace)
                if not hist:
                    continue
                picks=torch.tensor(data["isolated"]["choices"][i])
                key=(ideal[i]*picks[:,None]).sum(0)
                frames=measure(net,board.frames[i,ui.TOOLS],key,hist)
                item=dict(run=run,seed=cfg["seed"],arm=k,origin=o,i=i,first=claim["first"],
                     source=data["toolbar"],complete=claim["complete"],positions=frames)
                records.append(item)
                if not claim["complete"]:
                    print(run,k,i,item["first"],frames[0],frames[-1],flush=True)
    ck.record(root/"occlusion.json",dict(records=records))
    print("retained tool histories",len(records),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs",nargs="+",required=True)
    p.add_argument("--name",required=True)
    run(p.parse_args())
