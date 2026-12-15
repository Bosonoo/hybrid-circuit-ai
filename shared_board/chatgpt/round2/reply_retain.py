"""R1. Verify the endpoint and repeat earlier Q1R conversations.
Every reply changes the same live state, even on the old greedy checks.
"""
from pathlib import Path
import argparse
import os
import sys
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import WORK,load_json
from project import Spoken
from train import setup
from assemble import digest
from reply_model import restore,Replies
from mix_fit import FROZEN
from social_test import evaluate
from varied_panels import cases


def integrity(name,c,prefix,loader=restore,updates=10800):
    net,m = loader(name,c,"cpu",prefix)
    before = torch.load(WORK/f"Q1R_{name}.pt",map_location="cpu",weights_only=True)
    prior = before["meta"]
    assert m==load_json(WORK/f"{prefix}_{name}_train.json")
    assert m["previous"]=="Q1R" and m["updates"]==updates==m["milestones"][-1]["step"]
    assert m["model_parent"]==digest(before["model"])==prior["model_hash"]
    assert m["parent"]==prior["practice"] and prior["ended"]<=m["started"]<=m["ended"]
    current = net.state_dict()
    assert m["model_hash"]==digest(current)
    assert all(x.isfinite().all() for x in current.values())
    assert set(current)-set(before["model"])=={"shunt.weight","shunt.bias"}
    assert set(before["model"])<=set(current)
    active = [k for k,p in net.named_parameters() if k!="slow" and not k.startswith(FROZEN)]
    assert all(torch.equal(before["model"][k],v) for k,v in current.items() if k not in active)
    assert m["trainable"]==sum(current[k].numel() for k in active)
    assert m["total"]==sum(p.numel() for p in net.parameters())==prior["total"]+m["added"]
    assert m["state"]==prior["state"]==sum(x.numel() for x in net.start(1))
    print(name,"endpoint, frozen tensors and ancestry checked")


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names",nargs="+")
    ap.add_argument("--prefix",required=True)
    ap.add_argument("--stage",choices=("check","social"),required=True)
    args = ap.parse_args()
    device = "cuda" if args.stage=="social" else "cpu"
    setup(device)
    torch.use_deterministic_algorithms(True)
    d,p = [load_json(WORK/f"{q}.json") for q in ("practice","panels")]
    for name in args.names:
        if args.stage=="check":
            integrity(name,Spoken(d),args.prefix)
        else:
            evaluate(name,d,p,device,args.prefix,args.prefix,restore,Replies)
            evaluate(name,d,p,device,args.prefix,args.prefix+"w",restore,Replies,cases)
