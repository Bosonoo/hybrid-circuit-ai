"""Corrected subset digest, independent forward or reversed audit of an existing exam, no writes on the worker.

Supply on standard input in an isolated process with the frozen SEAFOLD
directory as cwd. The only result is a vector of mismatch counts per panel.
"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
import torch
import seafold_read as r
from seafold_read import w


def diff(a,b):
    assert a.keys()==b.keys()
    row=[int(a.get("account")!=b.get("account")),0,0,0,0]
    for k in a:
        if k=="account":continue
        assert a[k].keys()==b[k].keys()=={"ids","start","end","bad"}
        for j,t in enumerate(("start","end","ids","bad")):
            row[j+1]+=int(a[k][t]!=b[k][t])
    return row


def install(model,folder,seen,arm):
    assert w.flat(model)==seen["start"]
    if arm!="frozen":
        record=w.read(folder/"fit.json")
        assert record["method"]["parent"]==seen["start"]
        w.load_flat(folder/"editable.f32",w.select(model),w.CHANGE,record["trained"])
        assert w.flat(model,w.select(model))==record["method"]["immutable"]
    assert w.flat(model)==seen["final"]


@torch.no_grad()
def audit(root,arm,reverse):
    config=w.prepare(root,"cuda")
    assert arm in ("frozen","aligned","shuffled")
    model=w.build(root,config,"cuda",False).requires_grad_(False)
    folder=root/("course_"+arm)
    seen=w.read(folder/"exam.json")["proof"]
    install(model,folder,seen,arm)
    q=w.read(root/"queries.json")
    mask=torch.tensor(q["legal"],dtype=torch.bool)
    rolls=torch.tensor(q["noise"],dtype=torch.float64)
    engine=r.Clock(model,"cuda")
    rows=[]
    for index in (reversed(r.EXAM) if reverse else r.EXAM):
        path=folder/r.part(index)
        assert seen["results"][path.name]==w.digest(path)
        obs=r.examine(engine,mask,q,index,rolls,False)
        rows.append((r.EXAM.index(index),*diff(obs,w.read(path))))
    for x in sorted(rows):
        print(*x)
    print(int(engine.proof!=seen["clock"]),int(engine.ticks!=seen["steps"]))


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    assert sys.argv[2]in ("forward","reverse")
    audit(Path.cwd(),sys.argv[1],sys.argv[2]=="reverse")
