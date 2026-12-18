"""Small adjacent wells and paired printed requests. Examiner only."""
import numpy as np
import torch
import gamut_world as world
import duet_school as school


def panel(origin,mix,device):
    # Reserve a horizontal margin for leftmost and rightmost marks.
    # Every well has the same distribution independent of the question.
    n=len(mix)
    task,_,wells,colours,width=world.panel(origin,mix,"cpu","base")
    rng=np.random.default_rng(origin+1177)
    xy=np.stack((np.array([20,34,48,62])[None]+rng.integers(-1,2,(n,4)),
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




def instructions(origin,n):
    # Full eight-shape rotations in each set of eight. Never put a
    # practice-ordered pair in either position. Pair histories by layout.
    r=np.random.default_rng(origin+4201)
    items=[]
    for j in range(1+(n-1)//8):
        delta=(3,4,5)[(j+origin)%3]
        items.extend((i,(i+delta)%8) for i in range(8))
    order=r.permutation(n)
    labels=[items[i] for i in order]
    assert all(p in school.pairs("held") for p in labels)
    forms=r.permutation(n)%4
    def phrase(name,p,j):
        line=school.phrase(name[j],p)[:-1]+" now."
        assert len(line)<48
        return line
    yes=[phrase(school.TRANSFER,p,j) for p,j in zip(labels,forms,strict=True)]
    no=[phrase(school.DENY,p,j) for p,j in zip(labels,forms,strict=True)]
    return yes+yes+no+no,labels*4
