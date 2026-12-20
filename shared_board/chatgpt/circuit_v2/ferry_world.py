"""FERRY in-memory simulator. All environment labels stay on this side."""
import numpy as np
from keyway_world import Screen,PAPER,INK,OK,FLAG
from ferry_cases import TURN,CANCEL,layout,task

GOLD=(217,155,45)
FLASH=(184,117,43)


class Booth(Screen):
    def __init__(self,bank,panel,j,variant):
        info=layout(panel,j,variant)
        super().__init__(bank,info["case"])
        self.probe=info
        self.caps=layout(panel,j,"rotate" if info["flip"] else "normal")["caps"]
        self.centers=info["centers"]
        self.moves=False
        self.withdraw=False
        if info["flip"]:
            self.mapping=self.mapping[11:48]+self.mapping[:11]+self.mapping[48:]
            self.drawn=self.mapping.copy()
        self.drop_at=1
        self.message=""
        self.fresh=False
        self.position=0
        self.selection=""
        self.presses=[]
        self.noticed=0
        self.events=[]

    def announce(self,message,test=False):
        assert not self.done and not self.withdrawn and not self.down
        if test:
            self.caps=self.probe["caps"]
            self.moves=self.probe["shift"]
            self.withdraw=self.probe["cancel"]
        self.message=message
        self.fresh=True
        self.changed=True
        self.position=self.time

    def line(self,out,y,text):
        super().line(out,y,self.message if y==68 else text)

    def render(self):
        out=super().render()
        if self.done or self.withdrawn:
            return out
        if self.fresh:
            out[12:19,12:19]=FLASH
            return out
        for j,(x,word) in enumerate(zip(self.centers,self.caps,strict=True)):
            out[102:126,x-67:x+68]=INK
            out[103:125,x-66:x+67]=PAPER
            out[103:106,x-65:x-62]=GOLD
            self.label(out,x-59,106,word)
            out[111:118,x+31:x+38]=GOLD
        return out

    def which(self):
        if not self.done and not self.withdrawn and not self.fresh:
            for j,x in enumerate(self.centers):
                if 102<=self.y<126 and abs(self.x-x)<=67:
                    return j+100
        return super().which()

    def click(self,key):
        self.events.append(key)
        if key>=100:
            self.applied+=1
            self.selection=self.caps[key-100]
            self.release=self.time
            self.done=True
            self.changed=True
            return
        super().click(key)

    def step(self,a):
        super().step(a)
        if self.edge==1:
            self.presses.append((self.time,-1 if self.clicked is None else self.clicked))
        if self.fresh:
            self.fresh=False
            self.changed=True
        if self.time-self.position==TURN and self.moves:
            self.caps=self.caps[1:]+self.caps[:1]
            self.changed=True
        if self.time-self.position==CANCEL and self.withdraw:
            self.withdrawn=True
            self.release=self.time
            self.changed=True
