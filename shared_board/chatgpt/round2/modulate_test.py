"""Y1R. Fresh route and interruption of the new recurrent path."""
from pathlib import Path
import sys
import argparse
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import WORK,load_json,save_json
from spatial_model import load,LayoutStream
from project import Spoken
from route_panels import DEPTH,panel
from route_test import forward,QUIET,MOTION
from train import setup,clock

FRESH = 235399


@torch.inference_mode()
def run(name,d,device):
    c = Spoken(d)
    net,meta = load(name,c,device,"Y1R")
    assert not net.think.off
    agent = LayoutStream(net,c)
    out = dict(name=name,meta=meta,started=clock(),quiet=QUIET,movement=MOTION,salt=FRESH)
    trials = {}
    for kind in DEPTH:
        rows,want,view,key,proof = panel(kind,int(name[1]),FRESH)
        r = dict(inputs=key,want="".join(map(str,want)))
        ex = dict(example=proof)
        assert not net.think.off
        for mode in (("full","voltage","clear") if kind=="L" else ("full",)):
            items,trace = forward(agent,rows,want,view,mode)
            r.update(items)
            ex[mode] = trace
        if kind in "DL":
            net.think.off = True
            items,trace = forward(agent,rows,want,view,"full")
            net.think.off = False
            r["cut"] = items["full"]
            ex["cut"] = trace
        trials[kind],out[kind] = ex,r
        print(clock(),"Y1R",name,kind,"fresh done",flush=True)
    out["ended"] = clock()
    save_json(WORK/f"Y1R_{name}_fresh_examples.json",trials,compact=True)
    save_json(WORK/f"Y1R_{name}_fresh_result.json",out)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names",nargs="+")
    ap.add_argument("--device",default="cuda")
    args = ap.parse_args()
    setup(args.device)
    data = load_json(WORK/"practice.json")
    for n in args.names:
        assert n in [a+s for a in "CG" for s in "123"]
        run(n,data,args.device)
