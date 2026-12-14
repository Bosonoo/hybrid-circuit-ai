"""Local simulator for humans. This class handles pixels, the cursor and ink only."""
from pathlib import Path
import sys
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from paper import Paper,SIDE


class Board:
    def __init__(self,device):
        self.device = device
        self.pos = torch.tensor([[63.5,63.5]])
        self.rng = np.random.default_rng(31893)
        self.ticks = 0
        self.contact = False
        self.clear("paper")

    def clear(self,mode):
        self.mode = mode
        self.ink = Paper(self.pos)
        self.guide = torch.full_like(self.ink.frame,.5)
        self.path = []
        self.pending = False
        if mode=="spots":
            self.colour = torch.zeros(1,SIDE,SIDE,3)
            centers = []
            yy,xx = np.mgrid[:SIDE,:SIDE]
            for i in range(3):
                while True:
                    p = self.rng.integers(6,58,size=2)*2
                    if all(np.linalg.norm(p-q)>36 for q in centers):
                        break
                centers.append(p)
                idx = ((xx-p[0])**2+(yy-p[1])**2)<=9
                tone = torch.full((3,),.04)
                tone[i] = 1.
                self.colour[0][torch.from_numpy(idx)] = tone
        self.contact = False

    def add_point(self,x,y):
        # The user's marks are part of the simulated world. Only the resulting
        # frame, without a trace, label or goal, crosses the network interface.
        if self.mode!="guide" or not self.pending:
            return
        x,y = int(round(max(2,min(125,x)))),int(round(max(2,min(125,y))))
        a,b = self.path[-1] if self.path else (x,y)
        steps = max(abs(x-a),abs(y-b),1)
        for j in range(steps+1):
            col,row = round(a+(x-a)*j/steps),round(b+(y-b)*j/steps)
            self.guide[0,row,col] = .25
        self.path.append((x,y))
        col,row = self.path[0]
        self.guide[0,row-1:row+2,col-1:col+2] = .05

    def image(self):
        if self.mode=="paper":
            return self.ink.frame
        if self.mode=="spots":
            return torch.where(self.ink.frame[...,None]<.49,
                               self.ink.frame[...,None],self.colour)
        grey = torch.minimum(self.ink.frame,self.guide)
        col,row = (int(round(v)) for v in self.pos[0].tolist())
        grey[0,max(0,row-1):row+2,max(0,col-1):col+2] = .95
        return grey

    def hear(self,text):
        return self.device.hear(text,self.image())

    def advance(self,n=1):
        for _ in range(n):
            before = self.pos
            self.pos,z = self.device.tick(self.pos,self.image())
            self.contact = bool(z[0])
            if self.contact:
                self.ink.add(before,self.pos,z)
            self.ticks += 1

    def pixels(self):
        # Enlarge contrast for the human viewing the monochrome display.
        if self.mode=="spots":
            rgb = (self.colour[0].numpy()*209.+27.).astype(np.uint8)
            rgb[self.ink.frame[0].numpy()<.49] = (238,228,191)
        else:
            raw = (self.guide if self.pending else self.image())[0].numpy()
            rgb = np.empty((SIDE,SIDE,3),np.uint8)
            rgb[:] = (253,251,244)
            rgb[raw<.4] = (163,175,177)
            rgb[raw<.18] = (23,48,66)
            rgb[raw>.7] = (228,133,60)
        return f"P6\n{SIDE} {SIDE}\n255\n".encode()+rgb.tobytes()
