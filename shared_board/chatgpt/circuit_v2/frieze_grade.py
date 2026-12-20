"""Rebuild the effects of a signed three-current tape, independent of training."""
import numpy as np
from frieze_deck import model,anchor,PITCH,STEPS
from frieze_world import Strip
from penname_world import segment


def wanted(layout,j,k):
    p=layout["pitch"]
    origin=np.array([layout["center"],layout["row"]])+p*anchor(j)
    result=set()
    strokes=model(k)
    for stroke in strokes:
        points=origin+(p/PITCH)*stroke
        for a,b in zip(points,points[1:]):
            result.update(segment(a,b))
    return result,len(strokes)


def covered(points,goal):
    if len(points)==0 or len(goal)==0:
        return 0.,0.
    q=np.asarray(list(points)).round().astype(int)
    b=np.asarray(list(goal)).round().astype(int)
    x,y=q.T+2
    w,z=b.T+2
    plane=np.zeros((454,804),bool)
    plane[z,w]=True
    first=plane[y,x]|plane[y+1,x]|plane[y-1,x]|plane[y,x-1]|plane[y,x+1]
    hit=first.copy()
    for i,j in ((1,1),(-1,1),(1,-1),(-1,-1),(0,2),(0,-2),(-2,0),(2,0)):
        hit|=plane[y+j,x+i]
    return float(first.mean()),float(hit.mean())


def quantify(points,payload,j,k,presses):
    goal,n=wanted(payload,j,k)
    cov=covered(goal,points)
    keep=covered(points,goal)
    return dict(index=j,identity=k,presses=presses,required=n,expected=len(goal),
        produced=len(points),**{name+str(v+1):value for v in (0,1) for name,value in
        (("coverage",cov[v]),("stray",1.-keep[v]),("success",
          int(cov[v]>=.9 and (1.-keep[v])<=.1 and presses==n)))})


def replay(layout,tape,starts):
    assert np.isfinite(tape).all() and len(tape)<=4000 and tape.shape[1]==3
    assert len(starts)<=6
    assert all(0<=a<len(tape) and (j==0 or a>=starts[j-1]+STEPS) for j,a in enumerate(starts))
    w=Strip(layout)
    groups=[]
    j=travel=held=0
    for start in starts:
        for cmd in tape[j:start]:
            w.step(cmd)
            travel+=int(w.down)
        prior=w.pen.copy()
        initial=w.presses
        j=min(start+STEPS,len(tape))
        for cmd in tape[start:j]:
            w.step(cmd)
        groups.append((w.pen-prior,w.presses-initial))
        held+=int(w.down)
    for cmd in tape[j:]:
        w.step(cmd)
        travel+=int(w.down)
    return w,groups,int(travel),held


def grade(layout,targets,tape,starts,error):
    w,marks,travel,held=replay(layout,tape,starts)
    good=int(not (error or travel or w.down or held) and len(starts)==6 and starts[-1]+STEPS<=len(tape))
    xs=[]
    for j,k in enumerate(targets):
        ink,n=marks[j] if j<len(marks) else (set(),0)
        xs.append(quantify(ink,layout,j,k,n))
    cols={}
    for d in (1,2):
        okay=[x["success"+str(d)] for x in xs]
        cols.update({"all"+str(d):int(good and all(okay)),
               "travel"+str(d):int(good and all(okay[::2])),
               "scene"+str(d):int(good and all(okay[1::2]))})
    return xs,dict(**cols,pixels=len(w.pen),extra=travel,stuck=int(w.down),at_end=held,
             presses=w.presses,clean=good,error=error,ticks=len(tape)),w
