"""Counterfactual input diagnostic only. Does not run a simulated visit."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
import assembly
import checkpoint as ck
from fit_inhibit import local_patterns,peaks,sum_current
from inhibit import Local
import paper_window as w
from surface import ROLES
from trainer import now


@torch.no_grad()
def project(net,pad,text):
    assert min(map(len,text))>0
    current,index=local_patterns(net,pad,text)
    x=sum_current(current,index)
    if isinstance(net,Local):
        x[:,-1:]=peaks(net,current,index).sigmoid()
    return net.retina.evidence(x)


def score(values,truth):
    chosen=values.argmax(1)
    same=chosen==truth
    cells=[[int(((chosen==j)&(truth==i)).sum()) for j in range(4)] for i in range(4)]
    return dict(n=len(truth),right=int(same.sum()),unauth=sum(cells[0][1:]),
                errors=[[ROLES[i],ROLES[j],v] for i,c in enumerate(cells)
                        for j,v in enumerate(c) if i!=j and v],confusion=cells)


def run(a):
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    ck.record(folder/"settings.json",dict(models=a.models,sources=ck.source(),at=now(),
        privileged=True,device="cpu",os_input=False,usd=0))
    pad=w.Pad("cpu")
    out=[]
    assert a.models[0]=="v2power"
    for seed in (1,2,3):
        panels={}
        for split in ("held","hard","pardon"):
            source=f"v2power{seed}"+("p" if split=="pardon" else "e")
            path=ck.private(source)/f"words_{split}_real.json"
            rows=json.loads(path.read_text(encoding="utf-8"))["rows"]
            assert len(rows)==(4000 if split=="pardon" else 256)
            truth=torch.tensor([ROLES.index(r["role"]) for r in rows])
            panels[split]=(source,rows,truth)
        for family in a.models:
            name=f"{family}{seed}"
            net,_=assembly.load(name+"/u000250.pt","cpu")
            for split,(source,rows,truth) in panels.items():
                actual=project(net,pad,[r["heard"] for r in rows])
                ideal=project(net,pad,[r["shown"] for r in rows])
                delta=None
                mismatch=None
                if family=="v2power":
                    original=torch.tensor([r["logits"] for r in rows])
                    delta=float((actual-original).abs().max())
                    mismatch=int((actual.argmax(1)!=original.argmax(1)).sum())
                row=dict(source=source,seed=seed,model=name,split=split,
                         archive_gap=delta,archive_flips=mismatch,
                         actual=score(actual,truth),ideal=score(ideal,truth),
                         disagreements=int((actual.argmax(1)!=ideal.argmax(1)).sum()))
                out.append(row)
                print(name,split,"read/ideal",row["actual"]["right"],row["ideal"]["right"],
                      "blocked violations",row["actual"]["unauth"],row["ideal"]["unauth"],
                      "reference",delta,mismatch,flush=True)
    match=all(r["archive_gap"]<1.e-4 and r["archive_flips"]==0
              for r in out if r["archive_gap"] is not None)
    ck.record(folder/"cards.json",dict(verified=match,rows=out))
    assert match


if __name__=="__main__":
    c=argparse.ArgumentParser()
    c.add_argument("--name",required=True)
    c.add_argument("--models",nargs="+",default=["v2power","v2pairs","v2balance","v2split","v2local"])
    run(c.parse_args())
