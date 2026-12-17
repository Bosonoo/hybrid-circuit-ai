"""R3STILLR. Identical Y8 transitions and additional held contrast levels."""
from pathlib import Path
import sys
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from still_world import Faint,Night,ve,render


class Tint(ve.World):
    amount=.07

    def render(self):
        f=np.full((128,128),.5,np.float32)
        for x,y,w,h,shade in self.wins:
            f[y:y+h,x:x+w]=shade
        if self.target is not None:
            x,y=map(int,self.target)
            f[y:y+4,x:x+4]+=self.amount
        x,y=np.rint(self.pos).astype(int)
        f[y-1:y+2,x-1:x+2]=.95
        return f


class Trace(Tint):
    amount=-.025


def practice(seed,n):
    # Same worlds and hand moves as still_world.practice. The simulator
    # replaces half the high-contrast markers with additive offsets.
    gen=np.random.default_rng(298939+seed)
    scenes=[]
    for j in range(n):
        if j%4 in (0,1):
            w=(Night if j%2==0 else ve.World)(gen,"PF")
        else:
            w=Tint(gen,"PF")
            w.amount=(1 if j%2==0 else -1)*(.04,.085,.115)[(j//4)%3]
        scenes.append(w)
    previous=render(scenes)
    for j,w in enumerate(scenes):
        if j%7==0:
            w.target=None
            w._distract()
        elif j%5:
            w._new_target()
            if j%3==0:
                w.pos=(w.centre()+gen.normal(0.,4.,2)).clip(1,126)
    truth=torch.from_numpy(np.asarray([w.centre() if w.target is not None else [-512.,-512.]
                                     for w in scenes],np.float32))
    return previous,render(scenes),truth


def worlds(seed,theme,n):
    maker=dict(grey=ve.World,night=Night,shutter=ve.World,faint=Faint,light=Tint,trace=Trace)[theme]
    result=[maker(np.random.default_rng([seed,99,b]),"PF") for b in range(n)]
    if theme=="shutter":
        for w in result:
            if w.target is None:
                w._new_target()
    return result
