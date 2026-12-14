"""H1R. Check the frozen tensors, original and independent stories and repeated paths."""
import argparse
from functools import partial
import os
from pathlib import Path
import sys
import re
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))

from alias_panels import TEST,stories,DEPTH
from direct_practice import forms,LINK_MORE,QUESTION_MORE,ACTION_MORE
from alias_practice import LINK,QUERY,ACTION
from alias_model import Linked,load
from alias_test import evaluate
from chain_probe import evaluate as probe
from lessons import WORK,load_json,save_json
from assemble import digest
from project import Spoken
from train import setup

RESERVE = (
    ("Take {x} to mean {y}.","In our code {x} stands for {y}.",
     "I use the word {x} for {y}.","What I call {x} means {y}.",
     "Our name for {y} will be {x}.","I use {x} whenever I mean {y}.",
     "Instead of {y} I say {x}.","From now on {x} means {y}."),
    ("Which colour goes with the name {x}?","Tell me the colour that {x} stands for.",
     "What colour was I calling {x}?","Do you remember what colour {x} means?",
     "What was the colour for {x}?","If I say {x}, which colour do I mean?"),
    ("Move across to {x}.","Go to the one with the name {x}.","Please reach the target named {x}.",
     "Take the mouse over to {x}.","Could you touch the spot called {x}?","Point towards {x}."))
SALT = 728433
TRAIL = 662785
fresh = partial(stories,reserve=RESERVE)


def check(d,c):
    key = lambda s:tuple(re.findall(r"[a-z0-9]+",s.lower()))
    def inventory(items):
        return {key(s) for group in items for s in group}
    practices = inventory((LINK,QUERY,ACTION,LINK_MORE,QUESTION_MORE,ACTION_MORE,*forms()))
    a,b = inventory(TEST),inventory(RESERVE)
    assert not (a&b or a&practices or b&practices),(a&b,a&practices,b&practices)
    assert len(a)==len(b)==20
    for seed in (1,2,3):
        for k in DEPTH:
            fresh(k,seed,d,c,SALT)
    print("Alias forms separate",len(practices),len(a),len(b),"all independent stories checked")


def validate(name,c):
    parent,old = load(name,c,"cpu","H1")
    net,meta = load(name,c,"cpu","H1R")
    assert meta["previous"]=="H1" and meta["updates"]==9600 and meta["parent"]==old["practice"]
    assert meta==load_json(WORK/f"H1R_{name}_train.json")
    prior = parent.state_dict()
    x = net.state_dict()
    assert digest(prior)==meta["model_parent"]
    assert all(meta[k]==old[k] for k in ("state","trainable","total"))
    assert all(t.isfinite().all() for t in x.values()) and prior.keys()==x.keys()
    changes = {k for k,p in net.named_parameters() if k.startswith("relations.")}
    assert all(torch.equal(prior[k],v) for k,v in x.items() if k not in changes)
    assert sum(x[k].numel() for k in changes)==meta["trainable"]
    out = dict(name=name,model_hash=digest(x),model_parent=meta["model_parent"],
               unchanged=len(x)-len(changes),total=len(x),practice=meta["practice"])
    save_json(WORK/f"H1R_{name}_integrity_result.json",out)
    print(name,"H1R parent and endpoint verified")


def revised(name,c,device,_):
    return load(name,c,device,"H1R")


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("runs",nargs="+")
    ap.add_argument("--stage",choices=["check","confirm","fresh","probe"],default="check")
    ap.add_argument("--device",default="cuda")
    a = ap.parse_args()
    if a.stage=="probe":
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.use_deterministic_algorithms(True)
    setup(a.device)
    d = load_json(WORK/"practice.json")
    c = Spoken(d)
    if a.stage=="check":
        check(d,c)
    else:
        for name in a.runs:
            if a.stage=="confirm":
                validate(name,c)
            elif a.stage=="fresh":
                evaluate(name,d,c,a.device,"H1Rv",revised,Linked,SALT,fresh)
            else:
                probe(name,d,c,a.device,"H1R","H1Rx",TRAIL)
