"""BOOKENDR. A fixed attenuation to zero for page deposits after eight occupied rows."""
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from inset_cell import ROWS

LIMIT=8


def narrow(x,pieces):
    assert x.ndim==pieces.ndim==3 and x.shape[:2]==pieces.shape[:2] and x.shape[1]==ROWS
    occupied=x[:,:,-1:].gt(0).long().cumsum(1)
    use=occupied<=LIMIT
    return torch.where(use,x,0.),torch.where(use,pieces,0)


def restrict(field):
    deposit=field.deposit
    def limited(x,pieces):
        return deposit(*narrow(x,pieces))
    field.deposit=limited
