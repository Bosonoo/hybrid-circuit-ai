"""Training-only centre labels, and simulated trays for a second task."""
import numpy as np
import torch
import dial_world as field
from mini_windows import ICONS


PRACTICE=19811023
NORMAL=19831049
DIM=19851053
OFFSET=607234
TRAY=(7,0,1,3)
ARMS=("standard","mute","drop","turn","missing","duplicate")


def examples(seed):
    # Successful clicks on the text badge give 128 centred practice crops.
    # The generator knows identity. Only rendered pixels enter the filter.
    rng=np.random.default_rng(PRACTICE+seed)
    base=rng.uniform(.3,.7,size=(128,1,1,1))
    crop=np.broadcast_to(base,(128,3,11,11)).copy()
    amplitude=rng.uniform(.50,.83,size=(128,1))*rng.choice([-1.,1.],size=(128,1))
    colour=np.concatenate((.5+.5*amplitude,np.full_like(amplitude,.5),.5-.5*amplitude),1)
    crop[:,:,ICONS[TRAY[0]]]=colour[:,:,None]
    return torch.as_tensor(crop,dtype=torch.float32)


def learn(crops):
    z=crops[:,0]-crops[:,2]
    oriented=z*z.sum((1,2),keepdim=True).sign()
    bank=oriented.mean(0)
    return (bank/bank.square().sum())[None,None]


def deck(origin,n,device="cpu",arm="standard",stress=False):
    assert arm in ARMS
    condition={"missing":1,"duplicate":2}.get(arm,0)
    pack=field.make(origin,n,device,hard=origin==DIM,plain=not stress,icons=TRAY,
                    force=None if stress else condition)
    if arm=="turn":
        pack=pack._replace(start=(pack.start+2)%4)
    return pack
