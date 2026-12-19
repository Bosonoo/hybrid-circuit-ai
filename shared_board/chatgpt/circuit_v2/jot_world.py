"""Isolated two-pane test. Targets, examiner and simulator never enter the actor."""
import random
from keyway_world import Screen,PAPER

VISIT=(129,50,149)
RETURN=(65,75,178)
COVER=(144,127,100)


class Notebook(Screen):
    def __init__(self,bank,case):
        super().__init__(bank,case)
        self.note=""
        self.cover=False
        self.page=False
        self.message=""
        self.events=[]
        self.stroke=[]
        self.opens=self.home=self.saves=self.touched=0
        self.drop_at=1
        self.button=(25 if case["left"] else 770,
                     random.Random(case["scene"]+718).randint(223,385))
        self.done=True

    def request(self,message):
        # The next question cannot close the notebook or focus the chat.
        assert self.done and not self.page and not self.down and not self.pending
        self.message=message
        self.typed=0
        self.done=False
        self.changed=True
        self.text=self.send=""
        self.events=[]
        self.stroke=[]
        self.release=None
        self.focus=False
        self.shift=False
        self.opens=self.home=self.saves=self.touched=0

    def render(self):
        out=super().render()
        if self.done or self.withdrawn:
            return out
        x,y=self.button
        ink=RETURN if self.page else VISIT
        out[y-12:y+13,x-12:x+13]=ink
        out[y-1:y+2,x-7:x+8]=PAPER
        sign=-1 if self.page else 1
        for j in range(7):
            k=x+sign*(7-j)
            out[y-j:y-j+2,k-1:k+2]=PAPER
            out[y+j-1:y+j+1,k-1:k+2]=PAPER
        out[5:47,11:57]=PAPER
        self.label(out,14,17,"Notes" if self.page else "Chat")
        out[3:43,720:787]=ink
        if self.page:
            if self.cover:
                out[8:44,65:702]=COVER
            else:
                out[8:44,65:702]=PAPER
                super().line(out,15,self.note)
        return out

    def line(self,out,y,text):
        if y==68:
            return super().line(out,y,self.message)
        assert y==143
        return super().line(out,y,self.text)

    def which(self):
        if not self.done and not self.withdrawn:
            x,y=self.button
            if abs(self.x-x)<=12 and abs(self.y-y)<=12:
                return 98 if self.page else 97
        return super().which()

    def click(self,key):
        if key in (97,98):
            self.applied+=1
            if self.pending or self.text or self.shift:
                self.early+=1
            self.events.append((self.time,"back" if self.page else "open"))
            self.opens+=int(not self.page)
            self.home+=int(self.page)
            self.page=not self.page
            self.text=""
            self.focus=self.shift=False
            self.changed=True
        elif self.page and key==49 and self.focus:
            self.applied+=1
            if self.pending or not self.text:
                self.early+=1
            self.events.append((self.time,"save"))
            self.note=self.text
            self.stroke.append(self.note)
            self.cover=False
            self.text=""
            self.focus=self.shift=False
            self.saves+=1
            self.changed=True
        else:
            if key==49 and self.focus:
                self.events.append((self.time,"send"))
            super().click(key)

    def step(self,a):
        super().step(a)
        if self.edge>0 and self.page and self.clicked!=98:
            self.touched+=1
