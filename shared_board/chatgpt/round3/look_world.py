"""R3LOOK. The examiner presents a cue and a Y8-style button panel.

There are no button coordinates, hashes or crop labels in the input.
A button's badge is immediately right of its down-sampled marker site.
Only the examiner has access to the whole deck.
"""
from pathlib import Path
from typing import NamedTuple
import sys
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from still_world import ve,Night

SALTS=(904321,732763)
STYLES=("day","night","same_day","same_night")
N=128
VISIBLE=7
TRAINED=4


class Gallery(NamedTuple):
    paper:torch.Tensor
    start:torch.Tensor
    samples:torch.Tensor
    targets:torch.Tensor
    locations:torch.Tensor


def code(bits):
    return sum(int(x)*(1<<j) for j,x in enumerate(bits))


def unseen(bits):
    # Disjoint for all counts. A rotation or reflection may be familiar.
    key=code(bits)
    return (key^(key>>4)^(key>>8)^(key>>12))%4==0


def badges(rng,masses,test):
    used=set()
    patterns=[]
    for n in masses:
        while True:
            p=rng.permutation(np.arange(16)<n)
            if unseen(p)==test and code(p) not in used:
                used.add(code(p))
                patterns.append(p)
                break
    return np.stack(patterns).astype(np.float32)


def blank(w,night):
    f=np.full((128,128),.12 if night else .5,np.float32)
    for x,y,width,height,shade in w.wins:
        f[y:y+height,x:x+width]=.02+(shade-.2)*.38/.6 if night else shade
    return f


def generate(salt,style,n=N,test=True):
    night=style.endswith("night")
    same=style.startswith("same")
    count=VISIBLE if test else TRAINED
    # Change the badge drawings independently of the random scene.
    # Moving the goal does not change any screen pixel.
    a=np.random.default_rng([512857,salt,int(test)])
    b=np.random.default_rng([349147,salt,int(test)])
    images=[]
    starts=[]
    cues=[]
    targets=[]
    layout=[]
    for i in range(n):
        w=(Night if night else ve.World)(a,"PF")
        locations=[]
        while len(locations)<count:
            x,y=map(int,a.integers(2,29,2)*4)
            p=np.array([x,y])
            if np.linalg.norm(p+1.5-w.pos)>=24. and all(
                    np.abs(p-q).max()>=20 for q in locations):
                locations.append(p)
        locations=np.stack(locations)
        scene=blank(w,night)
        masses=[8]*count if same else a.choice(np.arange(4,13),count,replace=False).tolist()
        first,second=a.choice(count,2,replace=False)
        glyphs=badges(b,masses+[masses[first]],test)
        for (x,y),tile in zip(locations,glyphs[:count],strict=True):
            scene[y:y+4,x:x+4]=.8 if night else .05
            scene[y:y+4,x+4:x+8]=(.375-.25*tile if night else .25+.5*tile).reshape(4,4)
        images.append(scene)
        starts.append(w.pos)
        layout.append(locations+1.5)
        cues.append(.25+.5*glyphs[[first,second,-1]])
        targets.append(locations[[first,second]]+1.5)
    return Gallery(*(torch.from_numpy(np.asarray(z,dtype=np.float32))
                    for z in (images,starts,cues,targets,layout)))


# The pointer is rendered only by the environment. Cursor heading
# and target metadata are never arguments to the model.
def display(paper,pos):
    x,y=pos.round().long().unbind(-1)
    a=paper.clone()
    i=torch.arange(len(a))
    for dx in range(-1,2):
        for dy in range(-1,2):
            a[i,y+dy,x+dx]=.95
    return a
