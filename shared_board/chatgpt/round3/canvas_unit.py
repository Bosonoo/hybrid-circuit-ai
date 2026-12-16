"""R3CANVAS. Synthetic scorer and parser fixtures only.

This file has no model or checkpoint. Its privileged path generator
is limited to checking that the offline grader detects planted errors.
"""
from pathlib import Path
import sys

import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from canvas_report import (Visit,SALTS,STYLES,STAGES,FIRST,LAST,N,PAIRS,targets,trail,
    replay,score,STEPS,LIFT,TOUCH,SIDE,MOTION,LIMIT,TEACH,target_positions,retained,proof)


def synthetic(pos,ink,point):
    x,y=pos
    steps=[]
    def travel(a,b):
        nonlocal x,y
        while x!=a or y!=b:
            d=(int(a>x)-int(a<x),int(b>y)-int(b<y))
            steps.append(STEPS.index(d))
            x,y=x+d[0],y+d[1]
    if point>=0:
        travel(*target_positions(point))
    left=set(ink)
    def branch(a,b):
        left.remove(b*SIDE+a)
        for dx,dy in STEPS:
            u,v=a+dx,b+dy
            if 0<=u<SIDE and 0<=v<SIDE and v*SIDE+u in left:
                travel(u,v)
                branch(u,v)
                travel(a,b)
    while left:
        pixel=min(left)
        travel(pixel%SIDE,pixel//SIDE)
        steps.append(TOUCH)
        branch(x,y)
        steps.append(LIFT)
    path="".join(MOTION[i] for i in steps)
    assert len(path)<LIMIT and replay(path,pos,[x,y],False)[0]==ink
    return path,[x,y]


def check(w):
    ref=targets(w)
    def run(a,b,last,cross=False):
        records=[]
        for j in range(a,b):
            q=dict(start=last,finish=[],actions=[],cap=[False]*N,active=[False]*N,words=[],update=[])
            for i in range(N):
                t=(i+PAIRS)%N if cross else i
                event=w.rows[t][j]
                path,finish=synthetic(last[i],ref[j][t],event.point)
                q["words"].append(w.answers[t][j])
                q["update"].append(event.command==TEACH)
                q["actions"].append(path)
                q["finish"].append(finish)
            last=q["finish"]
            records.append(q)
        return records
    main=run(0,len(STAGES),w.origin.tolist())
    crossed=run(FIRST,LAST,main[FIRST-1]["finish"],True)
    result=dict(proof=w.stamp,tries=dict(normal=main,cross=crossed,blind=main[:LAST],
                                         mute=main[FIRST:LAST]))
    out=score(w,result,ref)
    for k in ("task","complete","finish","paint_ok","donor","cross_cost"):
        assert (out[k]==1).all()
    main[FIRST]["words"][0]="Incorrect."
    changed=score(w,result,ref)
    assert changed["complete"].sum()==PAIRS-1
    assert changed["movement_task"].sum()==PAIRS
    assert changed["voice_task"].sum()==PAIRS-1
    print(w.salt,w.stamp,proof(retained(w.salt)),"synthetic replay passed")


if __name__=="__main__":
    torch.set_num_threads(1)
    for salt in SALTS:
        check(Visit(salt,"long"))
