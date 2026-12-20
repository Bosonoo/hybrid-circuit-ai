"""Toy desktop. Hidden state and application effects never enter the model."""
import random
import numpy as np
from keyway_world import INK,PAPER,BACK
from ribbon_world import Editor

CAPTIONS=("Write","Chat","Files")


class Menu(Editor):
    def __init__(self,bank,case,message,view="natural",cursor=None):
        super().__init__(bank,case,message)
        self.view=view
        self.opened=-1
        self.selected=-1
        self.landed=0
        self.choices=[]
        u=random.Random(case["scene"]+3917)
        self.tiles=[(u.randint(x,x+55),u.randint(144,170)) for x in (114,310,520)]
        self.labels=list(range(3))
        u.shuffle(self.labels)
        if view=="mirror":
            self.labels=self.labels[1:]+self.labels[:1]
        if view=="double":
            self.labels=[case["face"]]*3
        if view=="missing":
            self.labels=[2]*3
        if cursor is not None:
            self.x,self.y=cursor
        self.wish=""

    def render(self):
        if self.withdrawn or self.done:
            return super().render()
        if self.opened>=0:
            out=super().render()
            out[:52]=(19,95,103)
            out[8:37,22:110]=PAPER
            self.label(out,30,14,CAPTIONS[self.opened])
            return out
        out=np.empty((450,800,3),np.uint8)
        out[:]=BACK
        out[:52]=(96,65,126)
        out[60:101,60:710]=PAPER
        self.line(out,68,self.message)
        for (x,y),label in zip(self.tiles,self.labels,strict=True):
            out[y-22:y+23,x-67:x+68]=INK
            out[y-20:y+21,x-65:x+66]=PAPER
            out[y-22:y-17,x-67:x-62]=(217,155,45)
            self.label(out,x-57,y-8,CAPTIONS[label])
        return out

    def which(self):
        if self.opened>=0:
            return super().which()
        if self.withdrawn:
            return None
        for j,(x,y) in enumerate(self.tiles):
            if abs(self.x-x)<=67 and abs(self.y-y)<=22:
                return 100+j
        return None

    def click(self,key):
        if self.opened<0:
            self.selected=self.labels[key-100]
            self.opened=(1-self.selected if self.view=="wrong" and self.selected<2 else self.selected)
            self.landed=self.time
            self.changed=True
        else:
            super().click(key)

    def step(self,signal):
        was=self.opened
        super().step(signal)
        if was<0 and self.edge==1:
            index=self.clicked
            self.choices.append(-1 if index is None else self.labels[index-100])
        if self.opened<0 and self.time==10:
            if self.view=="withdraw":
                self.withdrawn=True
                self.changed=True
            if self.view=="shift":
                self.labels=self.labels[1:]+self.labels[:1]
                self.changed=True
