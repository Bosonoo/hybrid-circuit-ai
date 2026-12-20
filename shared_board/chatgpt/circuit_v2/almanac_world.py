"""Only the world knows which key was touched. No real input or external contacts."""
import random
import numpy as np
from almanac_cases import VERBS
from keyway_world import Screen,INK,BACK,EDGE,PAPER,OK,FLAG


class Pad(Screen):
    def __init__(self,atlas,face,scene):
        self.ink=255-atlas[face]
        r=random.Random(scene)
        self.x=float(r.randrange(20,781))
        self.y=float(r.randrange(75,145))
        order=list(range(len(VERBS)))
        r.shuffle(order)
        self.layout=order
        bottom=r.randint(64,96)
        left=r.randint(67,390)
        delta=r.randint(104,153)
        top=r.randint(210,304)
        self.keys=[(left+delta*(j%3),top+bottom*(j//3)) for j in range(6)]
        self.down=self.withdrawn=False
        self.case=dict(cancel=False)
        self.changed=True
        self.message=""
        self.played=[]
        self.pending=[]
        self.edge=self.missed=self.attempts=self.time=0
        self.clicked=None

    def show(self,text):
        assert 0<len(text)<=72
        self.message=text
        self.changed=True
        return self.frame()

    def render(self):
        out=np.empty((450,800,3),np.uint8)
        out[:]=BACK
        out[:12]=FLAG if self.withdrawn else INK
        out[14:44,64:691]=PAPER
        self.line(out,20,self.message)
        if self.withdrawn:
            return out
        out[146:170,65:730]=PAPER
        self.label(out,80,150," ".join(VERBS[v] for v in self.played)[-72:])
        for (x,y),idx in zip(self.keys,self.layout,strict=True):
            out[y-17:y+18,x-36:x+37]=EDGE
            out[y-15:y+16,x-34:x+35]=PAPER
            self.label(out,x-24,y-8," "+VERBS[idx])
        return out

    def which(self):
        if self.withdrawn:
            return None
        for (x,y),k in zip(self.keys,self.layout,strict=True):
            if abs(self.x-x)<=36 and abs(self.y-y)<=17:
                return k
        return None

    def click(self,k):
        self.played.append(k)
        self.changed=True

    def cancel(self):
        self.withdrawn=True
        self.down=False
        self.clicked=None
        self.changed=True
