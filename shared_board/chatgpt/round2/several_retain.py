"""V2. Check all the starting tensors and repeat the prescribed language tests."""
from pathlib import Path
import sys
import argparse
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import WORK,load_json
from project import Spoken
from train import setup
from assemble import digest
from several_model import restore
from alias_model import Linked
from mix_fit import FROZEN
from refer_test import test
from social_test import evaluate


def integrity(name,c,prefix,steps=9300):
    net,m = restore(name,c,"cpu",prefix)
    before = torch.load(WORK/f"Q1R_{name}.pt",map_location="cpu",weights_only=True)
    previous = before["meta"]
    assert m==load_json(WORK/f"{prefix}_{name}_train.json")
    assert m["previous"]=="Q1R" and m["updates"]==steps==m["milestones"][-1]["step"]
    assert m["model_parent"]==digest(before["model"])==previous["model_hash"]
    assert m["parent"]==previous["practice"] and previous["ended"]<=m["started"]<=m["ended"]
    current = net.state_dict()
    assert m["model_hash"]==digest(current)
    assert all(x.isfinite().all() for x in current.values())
    assert {k for k in current if not k.startswith("currents.")}==set(before["model"])
    active = [k for k,p in net.named_parameters() if k!="slow" and not k.startswith(FROZEN)]
    assert all(torch.equal(before["model"][k],v) for k,v in current.items() if k not in active)
    assert m["trainable"]==sum(current[k].numel() for k in active)
    assert m["total"]==sum(p.numel() for p in net.parameters())==previous["total"]+m["added"]
    assert m["state"]==previous["state"]==sum(x.numel() for x in net.start(1))
    print(name,"endpoint, frozen tensors and ancestry checked")


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names",nargs="+")
    ap.add_argument("--prefix",required=True)
    ap.add_argument("--stage",choices=("check","cpu","gpu"),required=True)
    opt = ap.parse_args()
    device = "cuda" if opt.stage=="gpu" else "cpu"
    setup(device)
    d,p = [load_json(WORK/f"{k}.json") for k in ("practice","panels")]
    for name in opt.names:
        if opt.stage=="check":
            integrity(name,Spoken(d),opt.prefix)
        if opt.stage=="cpu":
            test(name,d,p,"language",device,opt.prefix,restore,Linked)
        if opt.stage=="gpu":
            test(name,d,p,"follow",device,opt.prefix,restore,Linked)
            evaluate(name,d,p,device,opt.prefix,opt.prefix,restore,Linked)
