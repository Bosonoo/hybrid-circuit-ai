"""A live Y8-style sandbox. The scene and the observer have disjoint state.

No OS, video or file output. The user can restore an alternative at
the same point. Fitted coefficients only come from local R3STILL files.
"""
import copy
from pathlib import Path
import sys
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from still_cell import ARMS,TAGS,OUT,checksum,fingerprint
from still_fit import trained
from still_world import ve,Night,Faint,render

CODE="R3SIGHT"
OFFSET=120529
THEMES=("day","night","faint")
WORDS=dict(event="Changes",blink="First look",level="Surface",both="Both")


def room(number,theme):
    if theme not in THEMES:
        raise ValueError("Unknown theme")
    maker={"day":ve.World,"night":Night,"faint":Faint}[theme]
    screen=maker(np.random.default_rng([OFFSET,number]),"PF")
    if screen.target is None:
        screen._new_target()
    return screen


class Sight:
    def __init__(self,tag="CPE1"):
        self.tag=tag
        self.model=trained(tag)
        self.mode="both"
        self.theme="day"
        self.number=1
        self.late=False
        self.bookmark=None
        self.reset()

    def reset(self):
        self.board=room(self.number,self.theme)
        self.volts=self.model.initial(1)
        self.time=0
        self.gaze=[]
        self.moving=False
        self.accepted=False
        self.obs=None
        self.trail=[self.board.pos.copy()]

    def snapshot(self):
        # The bookmark is for user-initiated branching. It is never
        # supplied to the observer's forward or motor call.
        return (self.number,self.theme,self.mode,self.late,self.time,
                copy.deepcopy(self.board),type(self.volts)(*(a.clone() for a in self.volts)),
                copy.deepcopy(self.gaze),self.moving,self.accepted,copy.deepcopy(self.trail),
                self.obs.copy() if self.obs is not None else None)

    def restore(self,item):
        (self.number,self.theme,self.mode,self.late,self.time,self.board,self.volts,self.gaze,
         self.moving,self.accepted,self.trail,self.obs)=copy.deepcopy(item)

    def key(self):
        image,position=render([self.board])
        return fingerprint((*self.volts,image,position,torch.tensor([self.time,int(self.late),
                            ARMS.index(self.mode),THEMES.index(self.theme)])))

    def place(self,x,y):
        self.board.target=np.clip(np.rint(np.array([x,y])-1.5),1,122)

    def clear(self):
        self.board.target=None

    def energy(self):
        return float(self.volts.confidence[0])

    def error(self):
        if self.board.target is None:
            return None
        return float(np.linalg.norm(self.board.centre()-self.board.pos))

    @torch.inference_mode()
    def step(self):
        # Only a rendered grey frame, the hand position, selected
        # sensor wiring and sample availability cross this boundary.
        frame,pos=render([self.board])
        delivered=not self.late or self.time>=8
        after,move,speed,accept,centres=self.model(frame,pos,self.volts,self.mode,delivered)
        self.obs=frame[0].numpy()
        self.time+=1
        self.volts=after
        self.gaze=centres[0].tolist()
        self.accepted=bool(accept[0])
        self.moving=bool(move[0])
        if self.moving:
            velocity=speed[0].numpy().astype(np.float64)
            amount=np.linalg.norm(velocity)
            if amount>6:
                velocity*=6/amount
            self.board.pos=(self.board.pos+velocity).clip(1,126)
        self.trail=(self.trail+[self.board.pos.copy()])[-32:]
        return self.moving
