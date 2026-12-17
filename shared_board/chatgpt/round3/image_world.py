"""R3ZOOMR. Seven pictures can subtend different angles in one frame.

The gallery uses the same three anonymous examples as R3GUIDER. The eye
gets the complete RGB screen. Sizes, correspondences, object count and
absence interventions belong to the simulator and examiner.
"""
from pathlib import Path
import sys
from typing import NamedTuple
import torch
import torch.nn.functional as F

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from step_world import case,panels as original,AT,dims,reduce,fingerprint

CODE="R3ZOOMR"
SALTS=(727211,302681)
STYLES=("normal","enlarged","reduced","mixed","twin","nearest","bicubic")
N=96


class Gallery(NamedTuple):
    pixels:torch.Tensor
    centres:torch.Tensor
    hand:torch.Tensor
    missing:torch.Tensor
    sides:torch.Tensor
    def proof(self):
        return fingerprint(self)


def panels(w,salt,which,k):
    base=original(w,salt,which,"twin" if k=="twin" else "free")
    n=len(w.targets)
    g=torch.Generator().manual_seed(399391+salt*13+which)
    group=n//4
    ids=torch.arange(n)//4
    rgb=base.pixels[::4].clone()
    xy=base.centres[::4].long()
    sides=11+torch.randint(5,(group,7),generator=g)*2
    if k in ("normal","enlarged","reduced"):
        sides.fill_({"normal":15,"enlarged":17,"reduced":13}[k])
    mode=k if k in ("nearest","bicubic") else "bilinear"
    kwargs={} if mode=="nearest" else dict(align_corners=False)
    motifs=rgb.new_zeros(group,7,3,15,15)
    for i,points in enumerate(xy.tolist()):
        for a,(x,y) in enumerate(points):
            assert 9<=x<=118 and 9<=y<=118
            motifs[i,a]=rgb[i,y-7:y+8,x-7:x+8].permute(2,0,1)
            rgb[i,y-7:y+8,x-7:x+8]=.02
    for u in sides.unique().tolist():
        b,j=torch.where(sides==u)
        images=F.interpolate(motifs[b,j],(u,u),mode=mode,**kwargs).clamp(0.,1.).permute(0,2,3,1)
        r=u//2
        for a,(i,(x,y)) in enumerate(zip(b.tolist(),xy[b,j].tolist(),strict=True)):
            rgb[i,y-r:y+r+1,x-r:x+r+1]=images[a]
    frames=rgb[ids]
    missing=frames.clone()
    target=w.targets[:,3*which+1,1]
    for i,(x,y) in enumerate(xy[ids,target].tolist()):
        r=int(sides[ids[i],target[i]])//2
        missing[i,y-r:y+r+1,x-r:x+r+1]=.02
    return Gallery(frames,base.centres,base.hand,missing,sides[ids])
