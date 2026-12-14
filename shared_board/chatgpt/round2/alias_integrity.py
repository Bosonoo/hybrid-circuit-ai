"""Verify H1 parents, frozen tensors, endpoint hashes and update counts locally."""
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))

from alias_model import load
from assemble import digest
from companion import load as parent
from lessons import WORK,load_json,save_json
from project import Spoken
from train import setup


def validate(name,c):
    before,pr = parent(name,c,"cpu","I1R")
    after,meta = load(name,c,"cpu","H1")
    assert meta==load_json(WORK/f"H1_{name}_train.json")
    assert meta["name"]==name and meta["previous"]=="I1R"
    assert meta["updates"]==6000 and meta["parent"]==pr["practice"]
    assert digest(before.state_dict())==meta["model_parent"]==pr["model_hash"]
    parameters = after.state_dict()
    old = before.state_dict()
    assert len(old)<len(parameters)
    assert all(torch.equal(v,parameters[k]) for k,v in old.items())
    assert all(k in old or k.startswith("relations.") for k in parameters)
    assert all(t.isfinite().all() for t in parameters.values())
    assert meta["state"]==sum(x.numel() for x in after.start(1))
    assert meta["total"]==sum(p.numel() for p in after.parameters())
    assert meta["total"]==meta["trainable"]+pr["total"]
    z = dict(name=name,model_hash=digest(parameters),model_parent=digest(old),
             unchanged=len(old),total=len(parameters),practice=meta["practice"])
    save_json(WORK/f"H1_{name}_integrity_result.json",z)
    print(name,"H1 parent and endpoint checked")


if __name__=="__main__":
    setup("cpu")
    c = Spoken(load_json(WORK/"practice.json"))
    for name in sys.argv[1:]:
        validate(name,c)
