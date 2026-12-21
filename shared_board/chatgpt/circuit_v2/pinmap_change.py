"""PINMAP. Fixed token contacts, the inherited spelling values always remain unchanged."""
import copy
import torch
from inset_cell import WIDTH,FEATURE
from book_cell import norm
from pinmap_cases import SALT,KINDS

SHIFT=11
LIMIT=1.e-4


def columns(source):
    # The midpoint of each equal interval, rounded down to a column.
    return ((torch.arange(WIDTH)*2+1)*source)//(2*WIDTH)


def change(pin,parent,mode):
    assert mode in KINDS
    other=copy.copy(pin)
    w=pin.words
    assert w.shape==(4096,WIDTH) and not bool(w[:8].ne(0).any())
    if mode=="native":
        return other
    g=torch.Generator().manual_seed(SALT)
    if mode=="turn":
        z=w.roll(SHIFT,-1)
    elif mode=="span":
        z=norm(parent.detach().float().cpu())[:,columns(parent.shape[1])]
    elif mode=="common":
        z=(2*torch.randint(2,w.shape,generator=g)-1).float()
    else:
        order=torch.arange(len(w))
        order[8:]=torch.randperm(len(w)-8,generator=g)+8
        z=w[order]
    z[:8].zero_()
    other.words=z.contiguous()
    return other


def transported(net):
    # Right multiplication by a permutation in a linear map is just a
    # permutation of its input columns. Both word ends turn the same way.
    second=copy.deepcopy(net).eval().requires_grad_(False)
    with torch.no_grad():
        w=second.receive.weight
        assert w.shape[1]==FEATURE==2*WIDTH+8
        for j in (0,WIDTH):
            patch=w[:,j:j+WIDTH]
            patch.copy_(patch.roll(SHIFT,-1))
    return second


def compare(original,new):
    assert original["pairs"]==new["pairs"] and len(new["rows"])==640
    maximum=0.
    for x,y in zip(original["rows"],new["rows"],strict=True):
        for k in ("j","side","kind","pieces","exact","release","positive","threshold","right"):
            assert x[k]==y[k],(x["j"],x["kind"],k)
        delta=abs(x["strength"]-y["strength"])
        maximum=max(maximum,delta)
        assert delta<=LIMIT
    return maximum
