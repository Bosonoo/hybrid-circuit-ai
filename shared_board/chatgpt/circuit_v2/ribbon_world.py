"""Visual editor simulator. All labels, documents and scores live on this side."""
import random
import numpy as np
from keyway_world import Screen,PAPER


class Editor(Screen):
    """One visible line of a scrolling document. Wrap before the 65th character."""
    def __init__(self,bank,case,message):
        super().__init__(bank,case)
        self.message=message
        self.enter=(20,random.Random(case["scene"]+152).randint(235,383))
        self.row=0
        self.fragment=""

    def line(self,out,y,text):
        if y==68:
            return super().line(out,y,self.message)
        assert y==143
        super().line(out,y,self.fragment)
        self.label(out,632,y,f"{self.row%10000:04d}")

    def render(self):
        out=super().render()
        if not self.withdrawn and not self.done:
            x,y=self.enter
            out[y-12:y+13,x-12:x+13]=(102,52,147)
            out[y-5:y+3,x+4:x+7]=PAPER
            out[y+1:y+4,x-5:x+7]=PAPER
            out[y-2:y+7,x-6:x-3]=PAPER
        return out

    def which(self):
        if not (self.done or self.withdrawn):
            u,v=self.enter
            if abs(self.x-u)<=12 and abs(self.y-v)<=12:
                return 97
        return super().which()

    def click(self,key):
        if key in (48,49,50) or not self.focus:
            return super().click(key)
        self.applied+=1
        char="\n" if key==97 else self.symbol(key)
        self.typed+=1
        self.shift=False
        if self.case["drop"] and (self.typed==1 or self.typed%101==0):
            self.dropped+=1
        else:
            if self.pending:
                self.double+=1
            self.pending.append((self.time+self.delay,char))
        self.changed=True

    def step(self,signal):
        before=len(self.text)
        super().step(signal)
        for letter in self.text[before:]:
            if letter=="\n":
                self.row+=1
                self.fragment=""
            else:
                if len(self.fragment)==64:
                    self.row+=1
                    self.fragment=""
                self.fragment+=letter
