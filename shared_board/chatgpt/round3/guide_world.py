"""R3GUIDE. The pictures from each request become part of a larger screen.

The generator reuses the three original, anonymous cards on the task
screen. It doesn't inspect the answer when rendering. Four new pictures
appear elsewhere. Only after rendering does the scorer use a correct
card index to derive a point, or to create an absence intervention.
"""
from pathlib import Path
import sys
from typing import NamedTuple
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from rt_world import scene,Packet
from gesture_world import pools,segments,fingerprint
from still_world import ve
from look_world import blank

CODE="R3GUIDE"
SALTS=(342013,823069)
STYLES=("short","carrier","reverse","overflow")
N=96
AT=(3,8,11)
BG=16


class Screen(NamedTuple):
    pixels:torch.Tensor
    centres:torch.Tensor
    hand:torch.Tensor
    missing:torch.Tensor
    def proof(self):
        return fingerprint(self)


def paint(motifs,g):
    idx=torch.arange(5)
    ink=segments("cpu")[idx,motifs[...,:-1],motifs[...,1:]].amax(-3)
    rand=lambda *shape:torch.rand(*shape,generator=g)
    gain=.73+.25*rand(*ink.shape[:-2],1,1,1)
    return gain*ink[...,None]*torch.tensor([.30,.72,.94])+.04*rand(*ink.shape,1)


def dims(rgb):
    return (rgb[...,2]-rgb[...,0]).clamp_min(0.)


def reduce(light):
    # Mean inside each 4x4 site. Blue minus red is zero for grey UI.
    return light.reshape(*light.shape[:-2],light.shape[-2]//4,4,
                           light.shape[-1]//4,4).mean((-1,-3))


def panels(w,salt,which):
    t=AT[which]
    # No border or name is rendered on the three source cards here.
    count=len(w.targets)
    n=count//4
    index=torch.arange(count)//4
    rgb=w.events.pixels[::4,t].view(n,15,3,15,3).transpose(1,2)
    g=torch.Generator().manual_seed(423931+salt*5+t)
    shapes,_=pools("cpu",True)
    # All four distractors come from the held-out shape population.
    # Do not reject accidental duplicates of the three original drawings.
    ids=torch.randint(len(shapes),(n,4),generator=g)
    tiles=torch.cat([rgb,paint(shapes[ids],g)],1)
    r=np.random.default_rng([92779,which,salt])
    boards=[]
    centres=[]
    hand=[]
    for i in range(n):
        world=ve.World(r,"PF")
        paper=torch.from_numpy(blank(world,which==1)).unsqueeze(-1).repeat(1,1,3)
        locations=[]
        while len(locations)<7:
            p=r.integers(1,28,size=2)*4
            if all(np.abs(p-q).max()>=24 for q in locations):
                locations.append(p)
        for image,(x,y) in zip(tiles[i],locations,strict=True):
            paper[y:y+16,x:x+16]=.02
            paper[y:y+15,x:x+15]=image
        boards.append(paper)
        centres.append(np.asarray(locations)+7.)
        hand.append(world.pos)
    frames=torch.stack(boards)[index]
    positions=torch.from_numpy(np.asarray(centres,np.float32))[index]
    start=torch.from_numpy(np.asarray(hand,np.float32))[index]
    assert torch.equal(frames,frames[::4][index])
    # This alternative screen is an intentional test intervention.
    # Keep the identical sentence, other pictures, previous visits,
    # and all window geometry. Remove just the intended motif.
    true_index=w.targets[:,3*which+1,1]
    missing=frames.clone()
    for i,(x,y) in enumerate((positions[torch.arange(count),true_index]-7).long().tolist()):
        missing[i,y:y+16,x:x+16]=.02
    return Screen(frames,positions,start,missing)


def practice(seed,n):
    q,_=pools("cpu",False)
    g=torch.Generator().manual_seed(952229+seed)
    p=q[torch.randperm(len(q),generator=g)[:n]]
    first,second=paint(p,g),paint(p,g)
    return first,second


def no_cards(packet):
    return Packet(packet.tail,packet.tokens,torch.zeros_like(packet.pixels))
