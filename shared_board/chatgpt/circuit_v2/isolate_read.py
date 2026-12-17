"""V2MREAD. In-circuit electrical isolation of memory reads between symbols.

The original slow loop, bank, key, sample contacts and all fast dynamics
still run. Only the momentary drive into layers three and four changes.
"""
import argparse
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch

import assembly
import checkpoint as ck
from core import Core
from rail_core import RailCore
import visits


class OpenCircuit:
    def memory(self,v1,v2,st,text=None,valid=None):
        read,links,key,last=super().memory(v1,v2,st,text,valid)
        if valid is None:
            read=torch.full_like(read,.5)
        else:
            read=torch.where(valid.unsqueeze(-1),read,.5)
        return read,links,key,last


class Muted(OpenCircuit,Core):
    pass


class MutedRail(OpenCircuit,RailCore):
    pass


def apply(net):
    # Only dispatch changes. Keep weights, buffers, precision and device.
    net.core.__class__={Core:Muted,RailCore:MutedRail}[type(net.core)]
    return net


def main(a):
    out=ck.private(a.name)
    out.mkdir(exist_ok=False)
    net,d=assembly.load(a.checkpoint,a.device)
    seed=net.core.seed
    q=net.core.initial(1)
    assert (q.links==.5).all() and (q.lread==.5).all()
    settings=dict(seed=seed,device=a.device,sources=ck.source(),checkpoint=a.checkpoint,
                  arms=["base","open"],origins=a.origins,os_input=False)
    ck.record(out/"settings.json",settings)
    results={}
    for method in settings["arms"]:
        if method=="open":
            apply(net)
        for origin in a.origins:
            report=visits.run(net,a.device,origin)
            tag=f"{method}_{origin}"
            ck.record(out/f"{tag}.json",dict(seed=seed,scene=origin,mode=method,**report))
            s=report["summary"]
            results[tag]=s
            print(seed,tag,{k:s[k]["ok"] for k in ("complete","clean","recall","swap_ok","unknown")},
                  s["before"]["hits"]["ok"],s["after"]["hits"]["ok"],s["after"]["hold"],flush=True)
    ck.record(out/"readout.json",results)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--checkpoint",required=True)
    cli.add_argument("--name",required=True)
    cli.add_argument("--device",default="cuda")
    cli.add_argument("--origins",type=int,nargs="+",default=(870037,940039))
    main(cli.parse_args())
