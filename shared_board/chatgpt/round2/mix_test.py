"""Evaluate revised endpoints without changing the original I1 evaluator."""
import argparse
from pathlib import Path
import sys

import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import WORK,load_json,save_json
from train import setup
from assemble import digest,check
from companion import Spoken,Session,load
from integrated_test import run

CHALLENGE = (925432,618891)


def confirm(names):
    c = Spoken(load_json(WORK/"practice.json"))
    for name in names:
        model,meta = load(name,c,"cpu","I1R")
        old,previous = load(name,c,"cpu","I1")
        assert digest(old.state_dict())==previous["model_hash"]==meta["model_parent"]
        assert previous["practice"]==meta["parent"]==meta["front"]
        assert digest(model.state_dict())==meta["model_hash"]
        assert all(meta[k]==previous[k] for k in ("total","state","eye_hash","retinal","bank"))
        assert meta["updates"]==11200 and meta==load_json(WORK/f"I1R_{name}_train.json")
        fixed = ("wires.","ink.","hand.","to_hand.","retina.","edit.talk.")
        current = model.state_dict()
        trained = {k for k,_ in model.named_parameters() if k!="slow" and not k.startswith(fixed)}
        assert all(k in trained or torch.equal(current[k],v) for k,v in old.state_dict().items())
        assert sum(current[k].numel() for k in trained)==meta["trainable"]
        assert meta["body_hash"]==digest({k:v for k,v in current.items() if not k.startswith("retina.")})
        check(model,c)
        save_json(WORK/f"I1R_{name}_assembly_result.json",meta)
        print(name,"confirmed",flush=True)


def trial(names,stage,device):
    if stage=="confirm":
        setup("cpu")
        confirm(names)
        return
    if stage in ("sequence","vision","fresh"):
        def same(name,c,device,tag):
            assert tag=="I1Rv"
            return load(name,c,device,"I1R")
        for name in names:
            if stage!="fresh":
                run([name],"sequence",device,"I1R")
            run([name],"sequence",device,"I1Rv",same,Session,seq_seed=CHALLENGE[0],salt=CHALLENGE[1])
            if stage=="vision":
                run([name],"eye",device,"I1R")
    else:
        run(names,stage,device,"I1R")


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("runs",nargs="+")
    ap.add_argument("--stage",default="all")
    ap.add_argument("--device",default="cuda")
    args = ap.parse_args()
    trial(args.runs,args.stage,args.device)
