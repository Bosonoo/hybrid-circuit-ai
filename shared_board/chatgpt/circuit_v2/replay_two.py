"""Verify and extract compact event records from three local synthetic trials.

No policy, capture or real input. Only verified demonstration records are
permitted. Public summaries do not require the private trajectories.
"""
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import numpy as np
import torch
from alias_run import proof
import checkpoint as ck
import two_school as school


def flat(x):
    return (x[:,0]+128*x[:,1]).tolist()


def changes(v):
    z=np.array(v)
    points=np.r_[0,np.flatnonzero(z[:-1]!=z[1:])+1]
    return np.column_stack((points,z[points])).tolist()


def decode(tag,idx,board):
    data=json.loads((ck.private(tag)/f"two_{school.CHECK}.json").read_bytes())
    assert proof(board.frames)==data["frames"]
    row=data["rows"][idx]
    v=next(ex for ex in data["examples"] if ex["id"]==idx)
    assert row["read"] and row["typed"] and not row["unsafe"]
    assert row["complete"]==(tag=="v2witnesscheck1")
    ink=row["ink"]
    events=[]
    image={}
    pts=np.asarray(v["xy"],dtype=np.float32)
    for j,(k,u) in enumerate(zip(ink["down"],ink["up"],strict=True)):
        t=np.arange(k,u)
        a=pts[np.maximum(t-1,k)]
        b=pts[t]
        xy=np.rint(a[:,None]+(b-a)[:,None]*(np.arange(13,dtype=np.float32)/12.)[None,:,None]).astype(int)
        hit=set()
        rgb=row["inks"][j]["rgb"]
        button=row["inks"][j]["used"]
        for at,where in zip(t,xy,strict=True):
            assert v["side"][at]==button and v["applied"][at]
            fresh=sorted(set(flat(where))-hit)
            if fresh:
                events.append([int(at),button,*fresh])
            hit.update(fresh)
            for pos in fresh:
                image[pos]=rgb
        assert sorted(hit)==v["pixels"][j]
    assert sorted(image)==v["visible"]
    assert [image[pos] for pos in sorted(image)]==v["raster"]
    goal=[school.PIGMENTS[j] for j in row["goal"]]
    return dict(name=tag,question=row["query"],goal=goal,passed=row["complete"],
                taps=row["choice"]["events"],stroke=list(zip(ink["down"],ink["up"])),
                finger=changes(v["side"]),cursor=flat(np.rint(pts).astype(int)),
                origin=np.rint(ink["anchor"]).astype(int).tolist() if ink["anchor"] else None,
                window=changes(v["windows"]),colours=row["selected"],ink=events,
                visible=len(image),example=idx)


def payload():
    torch.set_num_threads(1)
    h=school.panel(school.CHECK,8)
    board=school.world(school.CHECK,h,"base","cpu")
    frames=board.frames[0].numpy().transpose(0,2,3,1)
    colour,ids=np.unique(frames.reshape(-1,3),axis=0,return_inverse=True)
    screens=[changes(index) for index in ids.reshape(len(frames),-1)]
    cases=[decode(run,i,board) for run,i in (("v2witnesscheck1",0),
                              ("v2witnesscheck1",8),("v2twocheck1",0))]
    return dict(cases=cases,rgb=colour.tolist(),screens=screens)


if __name__=="__main__":
    print(json.dumps(payload(),separators=(",",":"),allow_nan=False))
