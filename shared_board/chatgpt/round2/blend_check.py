"""QA. Compare a single rounding operation without editing the evaluated model's source."""
import argparse
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import WORK,load_json,save_json
from train import setup,clock
from social_panels import panel,cases,B,CODES
from social_test import exchange
from alias_model import Linked,load
from project import Spoken
from silent_night import fingerprint

PANELS = ("F","B","F2","B2")
SALT = 821967
MODES = ("rounded","continuous")
BORDERS = (.01,.10,.25,.5,.75,.9,.99)


def groups(d,p,c,seed):
    previous,_,stamp = cases(d,p,c,seed)
    used = {r[key].lower() for worlds in previous.values() for r in worlds
            for key in ("owner","present","other")}
    count = B*3//4
    assert len(used)==count*3
    fresh = {k+"2":panel(d,p,c,seed,k,used,SALT) for k in ("F","B")}
    assert len(used)==count*5
    return {**{k:previous[k] for k in ("F","B")},**fresh},stamp


def bins(signal):
    assert np.isfinite(signal).all() and np.min(signal)>=0 and np.max(signal)<=1
    ix = np.searchsorted(BORDERS,signal,side="right")
    return np.bincount(ix,minlength=len(BORDERS)+1).tolist()


def data(system,stories,mode):
    unit = system.net.edit
    forward = unit.forward
    result = []
    def log(_layer,args,output):
        result.append(torch.sigmoid(output[:,2]).detach())
    hook = unit.gates.register_forward_hook(log)
    def apply(*args,**kwargs):
        assert len(args)<=4 and "hard" not in kwargs
        return forward(*args,**kwargs,hard=mode=="rounded")
    try:
        with patch.object(unit,"forward",apply):
            scores,example,_ = exchange(system,stories)
    finally:
        hook.remove()
    v = torch.stack(result).cpu().numpy()
    assert v.shape==(len(CODES),B)
    return dict(summary=scores,bins={k:bins(row) for k,row in zip(CODES,v)},sample=example[:2])


@torch.inference_mode()
def run(name,d,p,device):
    c = Spoken(d)
    net,meta = load(name,c,device,"Q1")
    system = Linked(net,c)
    inputs,stamp = groups(d,p,c,int(name[1]))
    original = load_json(WORK/f"Q1_{name}_social_result.json")
    assert meta==original["meta"] and stamp==original["inputs"]
    out = dict(started=clock(),name=name,meta=meta,source=stamp,salt=SALT)
    for k,world in inputs.items():
        x = data(system,world,"rounded")
        if k in ("F","B"):
            assert x["summary"]=={a:b for a,b in original[k].items() if a!="control"}
        y = data(system,world,"continuous")
        out[k] = dict(inputs=fingerprint(world),rounded=x,continuous=y)
        print(clock(),name,k,"recorded",flush=True)
    out["ended"] = clock()
    save_json(WORK/f"QA_{name}_result.json",out,True)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names",nargs="+")
    ap.add_argument("--device",default="cuda")
    args = ap.parse_args()
    setup(args.device)
    d,p = [load_json(WORK/f"{k}.json") for k in ("practice","panels")]
    if args.names==["check"]:
        for seed in (1,2,3):
            g,h = groups(d,p,Spoken(d),seed)
            assert len(g)==4
            print(seed,h,[fingerprint(g[k]) for k in PANELS])
        assert bins(np.array([0.,.009,.01,.10,.25,.5,.75,.9,.99,1.]))==[2,1,1,1,1,1,1,2]
    else:
        for name in args.names:
            run(name,d,p,args.device)
