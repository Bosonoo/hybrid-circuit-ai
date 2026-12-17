"""Hidden-twin experiment and short scrolls on aligned screens."""
from pathlib import Path
import sys
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from drift_world import scene,display

COUNT=64
STYLES=("day","night","hidden")
SALTS=(391021,658721)
FORKS=("same","swap","gone","diagonal","east","north","cover","foil")


def panels(d,images,hand):
    # Move the selected button one column left. Its badge is now
    # directly under the hand that just arrived. Construct a twin with
    # two different pixels only under the rendered mouse. Both images
    # have the same coarse totals. The reference stays unchanged.
    same,swap,gone,diagonal=images
    cover=same.roll(-4,dims=2)
    foil=cover.clone()
    for i,(px,py) in enumerate(hand.round().long().tolist()):
        tile=foil[i,py-1:py+2,px-1:px+2]
        x,y=map(int,(d.targets[i,0]-1.5).round().tolist())
        assert px-1>=x and px+1<=x+3 and py-1>=y and py+1<=y+3
        low=tile.argmin().item()
        high=tile.argmax().item()
        assert tile.min()!=tile.max()
        p,q=divmod(low,3)
        u,v=divmod(high,3)
        a,b=tile[p,q].clone(),tile[u,v].clone()
        tile[p,q],tile[u,v]=b,a
    assert not (cover==foil).flatten(1).all(-1).any()
    assert torch.equal(display(cover,hand),display(foil,hand))
    return torch.stack((same,swap,gone,diagonal,same.roll(4,2),same.roll(-4,1),cover,foil))


def goals(d):
    first,other=d.targets.unbind(1)
    none=torch.full_like(first,-512.)
    return torch.stack((first,other,none,first+torch.tensor([4.,-4.]),first+torch.tensor([4.,0.]),
                       first+torch.tensor([0.,-4.]),first+torch.tensor([-4.,0.]),none))
