"""R3DRIFT. Change only the badge at two buttons, after a shared history."""
from pathlib import Path
import sys
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from look_world import generate,unseen,code,display,Gallery

SALTS=(867773,396377)
COUNT=64
STYLES=("day","night","hidden","drop","late")
FORKS=("same","swap","gone","slide")


def marks(rng,n,hidden):
    seen=set()
    sums=set()
    out=[]
    while len(out)<n:
        if hidden:
            # Each disjoint quadrant always has two illuminated pixels.
            q=np.stack([rng.permutation([1,1,0,0]) for _ in range(4)])
            picture=q.reshape(2,2,2,2).transpose(0,2,1,3).reshape(16)
        else:
            picture=rng.permutation(np.arange(16)<8).astype(int)
        coarse=tuple(picture.reshape(2,2,2,2).sum((1,3)).flatten())
        if (unseen(picture) and code(picture) not in seen
                and (hidden or coarse not in sums)):
            out.append(picture)
            seen.add(code(picture))
            sums.add(coarse)
    return np.stack(out).astype(np.float32)


def scene(salt,style,n=COUNT):
    night=style=="night"
    hidden=style=="hidden"
    base=generate(salt,"same_night" if night else "same_day",n*3)
    rng=np.random.default_rng(522049+salt)
    start=[]
    target=[]
    layouts=[]
    samples=[]
    images={k:[] for k in FORKS}
    for screen,hand,locations in zip(base.paper,base.start,base.locations,strict=True):
        locations=locations.numpy()
        pos=hand.numpy()
        # Ensure the interruption has a fair chance to happen during travel.
        far=np.flatnonzero(np.linalg.norm(locations-pos,axis=1)>78.)
        if not len(far):
            continue
        i=int(rng.choice(far))
        a=locations[i]-pos
        displacement=locations-pos
        proj=np.clip((displacement@a)/(a@a),0,1)
        away=np.linalg.norm(displacement-proj[:,None]*a,axis=1)
        alt=np.flatnonzero(away>22.)
        if not len(alt):
            continue
        j=int(rng.choice(alt))
        patterns=marks(rng,8,hidden)
        values=(.375-.25*patterns if night else .25+.5*patterns).reshape(-1,4,4)
        paper=screen.numpy().copy()
        points=(locations-1.5).astype(int)
        for p,(x,y) in enumerate(points):
            paper[y:y+4,x+4:x+8]=values[p]
        swapped=paper.copy()
        gone=paper.copy()
        x,y=points[i]
        u,v=points[j]
        swapped[y:y+4,x+4:x+8]=values[j]
        swapped[v:v+4,u+4:u+8]=values[i]
        gone[y:y+4,x+4:x+8]=values[7]
        images["same"].append(paper)
        images["swap"].append(swapped)
        images["gone"].append(gone)
        images["slide"].append(np.roll(paper,(-4,4),axis=(0,1)))
        start.append(pos)
        target.append(locations[[i,j]])
        layouts.append(locations)
        samples.append(.25+.5*patterns[i])
        if len(samples)==n:
            break
    assert len(samples)==n
    def stack(rows):
        return torch.from_numpy(np.stack(rows))
    scene=Gallery(stack(images["same"]),stack(start),stack(samples),stack(target),stack(layouts))
    branches=torch.stack([stack(images[k]) for k in FORKS])
    return scene,branches
