"""Three visible tabs. Only a physical press can reveal the saved page."""
import numpy as np
from doorway_world import Menu
from keyway_world import Screen,PAPER
from bookplate_cases import sheet,WIDTH,HEIGHT

class Reading(Menu):
    def __init__(self,bank,case,message,content="",view="natural",cursor=None):
        super().__init__(bank,case,message,view,cursor)
        self.content=content
        self.viewing=False
        self.visits=0

    def render(self):
        out=super().render()
        if self.viewing and self.opened<0 and not self.withdrawn and not self.done:
            out[:52]=(116,76,51)
            out[8:37,22:110]=PAPER
            self.label(out,30,14,"Files")
            out[219:365,60:710]=PAPER
            visible=sheet(self.content)
            for i in range(HEIGHT):
                Screen.line(self,out,232+30*i,visible[WIDTH*i:WIDTH*(i+1)])
        return out

    def click(self,key):
        if self.opened<0 and self.labels[key-100]==2:
            self.selected=2
            self.viewing=True
            self.visits+=1
            self.changed=True
        else:
            super().click(key)
