"""E1R. Ink the gaze position that produced the learned stop decision."""
import argparse
import sys
from pathlib import Path
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import WORK,Codec,load_json
from retina import Observer,Retina,Watch
from train import setup


class LastTick(Retina):
    def forward(self,raw,state,weights=None):
        new,seen,active,point,contact = super().forward(raw,state,weights)
        # Active was computed from the previous latch. New.done includes
        # the current stop. Both are true together only on the final tap.
        return new,seen,active,point,contact | (active & new.done)


class Complete(Observer):
    def __init__(self,arm,c,seed):
        super().__init__(arm,c,seed,False)
        self.retina = LastTick(arm)


def locked(name,c,device,prefix="E1R"):
    obj = torch.load(WORK/f"E1_{name}.pt",map_location="cpu",weights_only=True)
    net = Complete(name[0],c,int(name[1]))
    net.load_state_dict(obj["model"],strict=True)
    assert obj["meta"]["name"]==name and obj["meta"]["updates"]==6400
    return net.to(device).eval(),obj["meta"]


if __name__=="__main__":
    from v10_world import referee
    from eye_test import evaluate
    ap = argparse.ArgumentParser()
    ap.add_argument("names",nargs="+")
    ap.add_argument("--device",default="cuda")
    args = ap.parse_args()
    setup(args.device)
    vd = referee()
    c = Codec(load_json(WORK/"practice.json"))
    for name in args.names:
        for prefix,seed,test in (("E1R",7,41071),("E1Rf",83,41081)):
            f = WORK/f"{prefix}_{name}_result.json"
            if f.exists() and "live" in load_json(f):
                print("Already complete",prefix,name)
                continue
            evaluate(vd,name,c,args.device,prefix,locked,Watch,seed,test)
