"""Rendered palette and physical well selection. Never imported by a circuit."""
import numpy as np
import torch
import coloured_canvas as paint
import gamut_world as world


def panel(origin,mix,device):
    # Reserve a horizontal margin for leftmost and rightmost marks.
    # Every well has the same distribution independent of the question.
    n=len(mix)
    task,_,wells,colours,width=world.panel(origin,mix,"cpu","base")
    rng=np.random.default_rng(origin+1177)
    xy=np.stack((np.array([23,45,67,89])[None]+rng.integers(-4,5,(n,4)),
                 rng.integers(66,70,(n,4))),axis=2)
    light=task.screen.light[:n].clone()
    for i,points in enumerate(xy):
        light[i,1:]=light[i,:1]
        r=int(width[i]//2)
        for j,(x,y) in enumerate(points):
            light[i,1:,:,y-r:y+r+1,x-r:x+r+1]=torch.as_tensor(colours[i,j])[:,None,None]
    task=task._replace(screen=task.screen._replace(light=light.repeat(4,1,1,1,1)))
    task=world.transform(task,lambda x:x.to(device))
    assert len(torch.unique(light.flatten(1),dim=0))==n
    return task,xy,wells,colours,width


def pick(trace,locations,colours,width):
    # Only applied positions, button edges and visible well geometry.
    # A brush without a colour defaults to black. No gesture label, desired
    # well or requested RGB can enter the application's event handler.
    points=trace.pos.detach().cpu().numpy()
    down,up=(v.detach().cpu().numpy() for v in (trace.down,trace.up))
    n=len(locations)
    rgb=np.zeros((len(points),3),np.uint8)
    chosen=np.full(len(points),-1,np.int64)
    for i,sequence in enumerate(points):
        j=i%n
        pressed=-1
        for t in np.flatnonzero(down[i]|up[i]):
            dx=np.abs(sequence[t]-locations[j])
            hits=np.flatnonzero((dx<width[j]/2).all(1))
            current=int(hits[0]) if len(hits)==1 else -1
            if down[i,t]:
                pressed=current
            elif up[i,t]:
                if current==pressed and current!=-1:
                    chosen[i]=current
                    rgb[i]=colours[j,current]
                pressed=-1
    return chosen,torch.tensor(rgb,device=trace.pos.device,dtype=torch.float32)/255.


def brush(board,rgb,mono):
    return paint.Canvas(*board,rgb,torch.full_like(board.appear,mono,dtype=torch.bool))


def reference(wells,colours,goals,n):
    # Privileged grading only. The circuit receives none of these labels.
    answer=np.zeros((n*4,3),np.uint8)
    for i in range(2*n):
        j=i%n
        ix=np.flatnonzero(wells[j]==goals[i])
        assert len(ix)==1
        answer[i]=colours[j,int(ix[0])]
    return answer
