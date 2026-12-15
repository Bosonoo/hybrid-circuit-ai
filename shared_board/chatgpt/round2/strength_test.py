"""OY. Separable contributions of one learned page voltage. No fitting."""
from pathlib import Path
import argparse
import os
import sys
from unittest.mock import patch
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import torch
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from page_test import (NAMES,GROUPS,bits,mark,roll,sample,LayoutStream,
                       load,Spoken,WORK,load_json,save_json,clock,setup,digest)
from spatial_mark import intervals,LENGTH

MODES = ("H0","P","K","W","B","E","BW","EW")
SALT = 529759


def strength(choice,j,mode):
    smooth = (2.*choice).sigmoid()
    step = (choice>0).float()
    if (mode.startswith("B") and j==2) or (mode.startswith("E") and j<2):
        return step,step
    keep = smooth if mode in ("P","K","B","E") else step
    write = smooth if mode in ("P","W","B","E","BW","EW") else step
    return keep,write


class Factor:
    def __init__(self,operation,mode):
        self.f,self.mode = operation,mode
        self.history = []
        self.difference = []

    def __call__(self,s,old,page,ink,hard):
        assert hard
        j = len(self.history)
        assert j<=3
        output = self.f(s,old,page,ink,hard)
        self.history.append(output.choice[:,0].clone())
        if j==3:
            self.difference.append(torch.zeros_like(output.choice[:,0],dtype=torch.bool))
            return output
        a,b = strength(output.choice,j,self.mode)
        prior = torch.lerp(old,page,a[:,:,None])
        target = torch.lerp(prior,s.what[:,None],(s.update*b)[:,:,None])
        if self.mode=="H0":
            assert torch.equal(target,output.page)
        if self.mode=="P":
            assert torch.equal(target,self.f(s,old,page,ink,False).page)
        assert torch.isfinite(target).all()
        self.difference.append((target!=output.page).flatten(1).any(1))
        return output._replace(page=target)


def radius(x):
    x = x.astype(np.float64)
    center = x.mean(axis=0)
    return float(np.sqrt(np.square(x-center).sum(1).mean()))


def radii(records,questions):
    changed = [t["i"]!=s["i"] for t,s in zip(questions,questions[len(questions)//2:]+
                                                    questions[:len(questions)//2],strict=True)]
    values = []
    for flip,rec in zip(changed,records,strict=True):
        pair = intervals(rec[:,3]>0)
        if len(pair)!=2:
            values.append(None)
            continue
        rs = [radius(rec[x:y,:2]) for x,y in pair]
        values.append(rs if flip else rs[::-1])
    return values


def trial(agent,mode,cases):
    unit = agent.net.layout
    adjust = Factor(unit.combine,mode)
    with patch.object(unit,"combine",adjust):
        result = roll(agent,cases)
    if mode=="H0":
        original = roll(agent,cases)
        assert all(np.array_equal(a,b) for a,b in zip(result,original,strict=True))
    path,later,early,reply,end = result
    rec = mark(path,cases,later)
    choices = torch.stack(adjust.history)
    assert choices.shape==(4,len(cases)) and torch.isfinite(choices).all()
    rec.update(signs=list(map(bits,(choices>0).tolist())),
               different=list(map(bits,torch.stack(adjust.difference).tolist())),
               early=bits(early),ack=bits((reply=="Okay.")&end))
    if mode in ("H0","P"):
        rec["radii"] = radii(path,cases)
        assert sum(x is not None for x in rec["radii"])==rec["meter"]["exact_count"]
    return rec,choices


@torch.inference_mode()
def run(name,d,p,device):
    assert name in NAMES
    c = Spoken(d)
    net,meta = load(name,c,device,"O1R")
    assert meta["model_hash"]==digest(net.state_dict())
    agent = LayoutStream(net,c)
    summary = dict(name=name,meta=meta,started=clock(),salt=SALT)
    for k in GROUPS:
        items,checksum = sample(d,p,int(name[1]),k,SALT)
        assert len(items)==320
        z = summary[k] = dict(inputs=checksum,examples=[items[0],items[160]])
        for mode in MODES:
            z[mode],volts = trial(agent,mode,items)
            if mode=="H0":
                ref = volts
                z["amplitude"] = np.median((2.*ref).sigmoid().cpu().numpy(),axis=1).tolist()
            else:
                assert torch.equal(volts,ref)
            print(clock(),name,k,mode,"complete",flush=True)
    assert meta["model_hash"]==digest(net.state_dict())
    summary["ended"] = clock()
    save_json(WORK/f"OY_{name}_result.json",summary,compact=True)


def check(d,p,device):
    from spatial_book import teacher
    from page_test import SALT as last
    for seed in (1,2,3):
        for k in GROUPS:
            items,h = sample(d,p,seed,k,SALT)
            assert h!=sample(d,p,seed,k,last)[1] and len(items)==320
            triples = np.array([[x[t] for t in ("i","j","r")] for x in items])
            x,v = teacher(*triples.T)
            xy = x*48.+64.
            data = np.zeros((len(x),LENGTH,4))
            data[:,:232] = np.concatenate((xy,v),axis=-1).reshape(len(x),-1,4)
            reference = np.array(radii(data,items))
            assert reference.min()>0
            alt = data.copy()
            alt[:,:,:2] = data[:,:,:2]*1.25+np.array([10,6])
            assert np.allclose(np.asarray(radii(alt,items))/reference,1.25)
            alt[0,:,3] = 0
            assert radii(alt,items)[0] is None
    u = torch.tensor([[-3.],[-.1],[.5],[1.2]],device=device)
    soft = torch.sigmoid(2.*u)
    hard = (u>0).float()
    table = ("000000","111111","101010","010101","111100","000011","010100","000001")
    for mode,code in zip(MODES,table,strict=True):
        actual = [v for j in range(3) for v in strength(u,j,mode)]
        assert all(torch.equal(x,hard if q=="0" else soft) for q,x in zip(code,actual,strict=True))
    print("Both panels and all factor, translation, scale and missed-contact checks passed",device)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names",nargs="+")
    ap.add_argument("--device",default="cuda")
    a = ap.parse_args()
    setup(a.device)
    torch.use_deterministic_algorithms(True)
    d,p = (load_json(WORK/f"{k}.json") for k in ("practice","panels"))
    if a.names==["check"]:
        check(d,p,a.device)
    else:
        for name in a.names:
            run(name,d,p,a.device)
