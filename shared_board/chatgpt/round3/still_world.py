"""Y8 screens via the existing simulator. Night uses the V11 palette.

The model only receives frame, proprioception and sample availability.
The examiner owns all object locations, timing, scene changes and labels.
"""
from pathlib import Path
import sys
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
BENCH=HERE.parents[2]/"hybrid-circuit-model"/"hybrid-circuit-model"/"independent_review"/"lane_bench"
sys.path[:0]=[str(HERE),str(BENCH)]
import vision_eye as ve
from still_cell import S

assert ve.S==S and ve.TS==4 and ve.VMAX==6 and ve.HIT==1.5


class Night(ve.World):
    def render(self):
        canvas=np.full((S,S),.12,np.float32)
        for x,y,w,h,level in self.wins:
            canvas[y:y+h,x:x+w]=.02+(level-.2)/.6*.38
        if self.target is not None:
            x,y=map(int,self.target)
            canvas[y:y+4,x:x+4]=.80
        x,y=(round(float(q)) for q in self.pos)
        canvas[max(y-1,0):y+2,max(x-1,0):x+2]=.95
        return canvas


class Faint(ve.World):
    def render(self):
        # World geometry unchanged. The low-contrast goal is drawn
        # before the pointer, by subtracting .07 from the local surface.
        canvas=np.full((S,S),.5,np.float32)
        for x,y,w,h,level in self.wins:
            canvas[y:y+h,x:x+w]=level
        if self.target is not None:
            x,y=map(int,self.target)
            canvas[y:y+4,x:x+4]-=.07
        x,y=(round(float(q)) for q in self.pos)
        canvas[max(y-1,0):y+2,max(x-1,0):x+2]=.95
        return canvas


def render(worlds):
    return (torch.from_numpy(np.stack([w.render() for w in worlds])),
            torch.from_numpy(np.array([w.pos for w in worlds],np.float32)))


def practice(seed,n):
    # For feature-learning only. Present the scene, one appearance
    # change and some examples at the hand. No test clock or motor trace.
    gen=np.random.default_rng(298939+seed)
    scenes=[(ve.World if j%2 else Night)(gen,"PF") for j in range(n)]
    previous=render(scenes)
    for j,w in enumerate(scenes):
        if j%7==0:
            w.target=None
            w._distract()
        elif j%5:
            w._new_target()
            if j%3==0:
                w.pos=(w.centre()+gen.normal(0.,4.,2)).clip(1,126)
    truth=torch.from_numpy(np.array([w.centre() if w.target is not None else [-512.,-512.]
                                     for w in scenes],np.float32))
    return previous,render(scenes),truth
