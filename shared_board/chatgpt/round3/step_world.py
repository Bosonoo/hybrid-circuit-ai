"""R3GUIDER. New layouts, including sub-block offsets and near twins."""
from pathlib import Path
import sys
import torch
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from guide_world import (scene,AT,Screen,panels as grid,practice,dims,reduce,paint,
                         pools,segments,fingerprint)
from guide_cell import unit

CODE="R3GUIDER"
SALTS=(659833,185363)
N=96
STYLES=("grid","free","reverse","twin","scale")
BOOK=None


def case(s,k,n=N):
    return scene(s,"reverse" if k=="reverse" else "carrier",n)


def analogues(rgb,g):
    # Construct a distractor for each of the three possible originals.
    # Use the gallery alone. No examiner index or requested picture.
    global BOOK
    if BOOK is None:
        shapes,_=pools("cpu",True)
        template=segments("cpu")[torch.arange(5),shapes[:,:-1],shapes[:,1:]].amax(1)
        BOOK=(unit(template.flatten(1)),shapes)
    library,shapes=BOOK
    confidence,index=(unit(dims(rgb).flatten(-2)) @ library.T).max(-1)
    assert confidence.min()>.9999
    ys=shapes[index].clone()
    i=torch.randint(6,ys.shape[:2],generator=g)
    y=ys.gather(2,i[...,None])
    jump=torch.randint(2,y.shape,generator=g)*2-1
    new=torch.where((y+jump<0)|(y+jump>5),y-jump,y+jump)
    ys.scatter_(2,i[...,None],new)
    assert (ys!=shapes[index]).sum(-1).eq(1).all()
    return paint(ys,g)


def panels(w,salt,which,k):
    # Use identical scenes for the non-grid controls, except for the
    # stated intervention. The fourth distractor is always unchanged.
    original=grid(w,salt,which)
    if k=="grid":
        return original
    g=torch.Generator().manual_seed(11887+7*salt+which)
    n=len(w.targets)
    group=n//4
    ids=torch.arange(n)//4
    top=(original.centres[::4]-7).long()
    # Shift in [0,3] independently, excluding (0,0).
    phase=torch.randint(1,16,(group,7),generator=g)
    places=top+torch.stack((phase%4,phase//4),-1)
    paper=original.pixels[::4].clone()
    tiles=torch.zeros(group,7,15,15,3)
    for b,row in enumerate(top.tolist()):
        for j,(x,y) in enumerate(row):
            tiles[b,j]=paper[b,y:y+15,x:x+15]
            paper[b,y:y+16,x:x+16]=.02
    if k=="twin":
        tiles[:,3:6]=analogues(tiles[:,:3],g)
    side=17 if k=="scale" else 15
    if side==17:
        tiles=F.interpolate(tiles.reshape(-1,15,15,3).permute(0,3,1,2),size=(17,17),
              mode="bilinear",align_corners=False).permute(0,2,3,1).reshape(group,7,17,17,3)
    for b,row in enumerate(places.tolist()):
        for j,(x,y) in enumerate(row):
            paper[b,y:y+side,x:x+side]=tiles[b,j]
    target=w.targets[:,3*which+1,1]
    frames=paper[ids]
    missing=frames.clone()
    for i,(x,y) in enumerate(places[ids,target].tolist()):
        missing[i,y:y+side,x:x+side]=.02
    centres=places.float()[ids]+side//2
    assert torch.equal(frames,frames[::4][ids])
    return Screen(frames,centres,original.hand,missing)
