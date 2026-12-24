"""In-memory desk only. Simulated paper can be opened by an actual click."""
from broadsheet_world import Desk as Base
from linocut_world import Sheet
from storymark_actor import PAPER
import numpy as np


class Desk(Base):
    def __init__(self,atlas,case,text):
        super().__init__(atlas,case,text)
        self.sheet=None
        self.opened=0
        self.leaf=""
        z=case["scene"]
        self.button=(120+((z*1717+3)%545),350+z%44)
        self.frame_at=(265+(z*967)%270,170+(z*983)%113,72+2*((z*317)%26))

    def render(self):
        rgb=super().render()
        if self.active and not(self.focus or self.done or self.withdrawn):
            x,y=self.button
            rgb[y-14:y+15,x-14:x+15]=PAPER
            rgb[y-7:y+8,x-5:x+6]=255
        return rgb

    def frame(self):
        if self.active and self.sheet is not None:return self.sheet.frame()
        return super().frame()

    def which(self):
        if not(self.focus or self.done or self.withdrawn):
            x,y=self.button
            if abs(self.x-x)<=14 and abs(self.y-y)<=14:return 51
        return super().which()

    def click(self,key):
        if key!=51:return super().click(key)
        assert self.active and not self.focus and self.sheet is None
        self.applied+=1
        self.opened=self.time
        self.sheet=Sheet(tuple(self.frame_at),(self.x,self.y))

    def step(self,a):
        if self.sheet is None or not self.active:return super().step(a)
        self.time+=1
        q=self.sheet
        before=q.down
        q.step(a)
        self.x,self.y=q.x,q.y
        self.edge=q.down-before
        self.down=bool(q.down)
        self.attempts+=int(self.edge==1)
        self.applied+=int(self.edge==-1)

    def transfer(self):
        x=super().transfer()
        q=x.pop("sheet")
        if q is not None:
            x["paper"]={k:v for k,v in q.__dict__.items()if k not in ("image","surface","prior","pen")}
            x["paper"]["points"]=sorted(q.pen)
            x["paper"]["rim"]=q.image[0,0].tolist()
        return x

    @classmethod
    def rebuild(cls,scene,atlas):
        x=dict(scene)
        paper=x.pop("paper",None)
        p=cls(atlas,x["case"],x["message"])
        p.__dict__.update(x)
        p.changed=True
        if paper:
            a=dict(paper)
            dots,rim=a.pop("points"),a.pop("rim")
            q=Sheet(tuple(a["frame_at"]),(0.,0.),a["odd"])
            q.__dict__.update(a)
            q.pen=set(map(tuple,dots))
            for x,y in q.pen:q.image[y,x]=(18,34,55)
            q.image[:12]=rim
            q.surface[:]=q.image
            p.sheet=q
        return p
