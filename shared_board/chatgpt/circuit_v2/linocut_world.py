"""Local drawn sheet. There is no reference or prompt in this device."""
from pathlib import Path
import numpy as np
from penname_cell import LEFT,NEXT,GATE,DOWN,UP
from penname_world import segment


class Sheet:
    def __init__(self,f,point,odd=False):
        self.n=self.presses=self.accepted=0
        self.down=0
        self.odd=odd
        self.perturbed=0
        self.x,self.y=map(float,point)
        self.pen=set()
        self.image=np.full((450,800,3),255,np.uint8)
        self.image[:12]=GATE
        self.surface=self.image.copy()
        self.frame_at=None
        self.paper(f)

    def paper(self,f):
        if self.frame_at is not None:
            for y in (self.frame_at[1]-96,self.frame_at[1]+96):
                self.image[y,:]=255
        self.frame_at=f
        cx,cy,size=f
        a,b=cx-size//2,cx+size//2
        for y in (cy-96,cy+96):
            self.image[y,a-4:a+5]=LEFT
            self.image[y,b-4:b+5]=NEXT
        # A registration mark may cover another object only during the
        # new viewport. Restore the old page pixels before returning light.
        for x,y in self.pen:self.image[y,x]=(18,34,55)
        self.surface[:]=self.image
        self.prior=None

    def cancel(self):
        self.image[:12]=(117,74,128)
        self.surface[:12]=self.image[:12]

    def frame(self):
        if self.prior is not None:self.surface[self.prior]=self.image[self.prior]
        x,y=round(self.x),round(self.y)
        self.prior=np.s_[y-4:y+5,x-4:x+5]
        self.surface[self.prior]=DOWN if self.down else UP
        return self.surface

    def step(self,command):
        dx,dy,p=map(float,command)
        assert dx*dx+dy*dy<=36.002 and 0<=p<=1
        old=(self.x,self.y)
        bias=.04*(-1 if self.n%2 else 1)if dx or dy else 0.
        gain=1.08 if self.odd else .98
        push=12 if self.odd and self.accepted==31 and not self.perturbed else 0
        self.perturbed|=int(bool(push))
        self.x=max(6.,min(793.,self.x+gain*dx+bias+push))
        self.y=max(6.,min(443.,self.y+gain*dy-bias))
        prior=self.down
        self.down=int(p>(.35 if prior else .65)or (not prior and p==.65))
        self.presses+=int(self.down and not prior)
        if self.down:
            self.accepted+=1
            here=(self.x,self.y)
            points=segment(old if prior else here,here)
            self.pen.update(points)
            for x,y in points:
                self.image[y,x]=(18,34,55)
                self.surface[y,x]=(18,34,55)
        self.n+=1

    def restore(self):
        # Rebuild from numerical simulator values alone. No frame buffer.
        import json
        xy=np.array(sorted(self.pen),dtype="i4").reshape(-1,2)
        numeric=json.loads(json.dumps({k:v for k,v in self.__dict__.items()
                             if k not in {"image","surface","prior","frame_at","pen"}}))
        p=Sheet(self.frame_at,(0.,0.),self.odd)
        p.__dict__.update(numeric)
        p.pen=set(map(tuple,xy.tolist()))
        for x,y in p.pen:p.image[y,x]=(18,34,55)
        p.image[:12]=self.image[:12]
        p.surface=p.image.copy()
        return p
