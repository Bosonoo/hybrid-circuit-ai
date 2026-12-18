"""Reconstruct the light at the secondary well. No actions are replaced."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import numpy as np
import torch
from alias_run import proof
import checkpoint as ck
from trainer import now
import two_school as school
from two_ui import Board
import mini_windows as ui


def evidence(rgb):
    def gap(x,y):
        return (rgb[:,:,2:4,x:y]-rgb[:,:,14:16,x:y]).mean((1,2,3))
    centre=gap(80,100)
    surround=.5*(gap(76,80)+gap(100,104))
    return centre,surround


def trajectories(board,run):
    rows=[]
    assert proof(board.frames)==run["frames"]
    for path in run["examples"]:
        i=path["id"]
        r=run["rows"][i]
        if not r["required"]:
            continue
        times=np.flatnonzero(np.asarray(path["windows"])==ui.TOOLS)
        if not len(times):
            continue
        assert min(times)>0
        xy=np.asarray(path["xy"])[times-1].round().astype(int)
        pointer=np.where(np.asarray(path["side"])[times-1]>0,.65,.98)
        raw=board.frames[i,ui.TOOLS,:,0:16,76:104].numpy()/255.
        tile=np.repeat(raw[None],len(times),axis=0)
        for j,(x,y) in enumerate(xy):
            if y<=16 and 75<=x<=104:
                tile[j,:,max(0,y-1):y+2,max(0,x-77):x-74]=pointer[j]
        def delta(x,y):
            return (tile[:,:,2:4,x:y]-tile[:,:,14:16,x:y]).mean((1,2,3))
        centre=delta(4,24)
        flank=(delta(0,4)+delta(24,28))*.5
        goal=school.colours.SWATCH[r["goal"][1]]/255.
        err=np.linalg.norm(tile[:,:,6:12,8:20].mean((2,3))-goal,axis=1)
        believed=centre>.65
        local=believed&((centre-flank)>.65)
        inactive=np.asarray(path["light"])[times,1]<.5
        rows.append(dict(id=i,failure=r["first"],n=len(times),level=float(centre.min()),
             outside=float(flank.min()),closest=float(err.min()),lost=int(inactive.sum()),
             lit=int(believed.sum()),spatial=int(local.sum()),
             after_press=int((believed&(np.asarray(path["side"])[:max(times)+1]==2).cumsum()[times].astype(bool)).sum()),
             disagreement=int((believed!=inactive).sum()),fresh=len(times)))
    return rows


def controls(seed):
    rng=np.random.default_rng(school.TRAIN+seed)
    board=ui.screens(school.TRAIN+seed,np.stack([rng.permutation(10)[:4] for _ in range(128)]),"base")
    rows=[]
    goal=board.paint[:,0].float()/255.
    for view in (ui.LAUNCH,ui.TOOLS,ui.WELLS,ui.SHEET):
        for condition in ("omitted","correct","wrong"):
            p=board.frames[:,view].float()/255.
            if condition!="omitted":
                paint=goal if condition=="correct" else 1.-goal
                p[:,:,2:16,80:100]=paint[:,:,None,None]
                p[:,:,2:4,80:100]=240./255.
                p[:,:,14:16,80:100]=16./255.
            delta,flank=evidence(p)
            same=(p[:,:,6:12,84:96].mean((2,3))-goal).norm(dim=1)<=.11
            expected=condition!="omitted"
            for method,seen in (("original",delta>.65),("local",(delta>.65)&(delta-flank>.65)),
                    ("after_release",(delta>.65)&expected)):
                rows.append(dict(seed=seed,view=view,condition=condition,n=len(p),method=method,
                    detects=int(seen.sum()),accepts=int((same&seen).sum()),
                    false=int((seen&~torch.full_like(seen,expected)).sum()),
                    misses=int((~seen&expected).sum()),minimum=float((delta-flank).min())))
    return rows


def audit(a):
    torch.set_num_threads(1)
    root=ck.private(a.input)
    run=json.loads((root/f"two_{school.CHECK}.json").read_bytes())
    board=school.world(school.CHECK,school.panel(school.CHECK,8),"base","cpu")
    out=ck.private(a.name)
    out.mkdir(exist_ok=False)
    rows=trajectories(board,run)
    controls_all=[x for i in (1,2,3) for x in controls(i)]
    ck.record(out/"lamp.json",dict(at=now(),input=a.input,frames=run["frames"],seed=run["seed"],
              rows=rows,controls=controls_all,sources=ck.source(),usd=0,os_input=False))
    print([(x["id"],x["lost"],x["lit"],x["spatial"],x["disagreement"]) for x in rows])
    for method in ("original","local","after_release"):
        tests=[r for r in controls_all if r["method"]==method]
        print(method,"false / miss / matched / wrong",sum(r["false"] for r in tests),
            sum(r["misses"] for r in tests),sum(r["accepts"] for r in tests if r["condition"]=="correct"),
            sum(r["accepts"] for r in tests if r["condition"]=="wrong"))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--input",required=True)
    p.add_argument("--name",required=True)
    audit(p.parse_args())
