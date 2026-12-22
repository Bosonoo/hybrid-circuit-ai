"""One temporary punctuation contact during the page deposit. No access to task or answers."""
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from inset_cell import ROWS,FEATURE
SHIFT=4
KEEP=.25


def surface(x,mode):
    assert x.ndim==3 and x.shape[1:]==(ROWS,FEATURE)
    if mode in ("local","prior","unplug"):
        return x
    assert mode in ("timely","delayed","advance")
    present=x[:,:,-1]
    boundary=x[:,:,-6]*present
    if mode=="delayed":
        boundary=torch.nn.functional.pad(boundary[:,:-SHIFT],(SHIFT,0))
    # The early condition is a retrospective intervention on the visible page.
    if mode=="advance":
        boundary=torch.nn.functional.pad(boundary[:,SHIFT:],(0,SHIFT))
    factor=1.-(1.-KEEP)*boundary
    before=torch.nn.functional.pad(factor[:,:-1].cumprod(1),(1,0),value=1.)
    y=x.clone()
    y[:,:,-3]=before*present
    return y


def limits(scores):
    old=scores["prior"]
    a=scores["timely"]
    enough=int(a["complete"]>=32 and min(a[k] for k in ("name","item","place","ending"))>=40
               and a["name"]+2>=old["name"])
    advance=int(enough and all(a["complete"]>=scores[b]["complete"]+4 for b in ("local","delayed")))
    return enough,advance
