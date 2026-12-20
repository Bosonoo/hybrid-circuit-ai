"""A blank simulated writing field. It never sees a target string."""
import math
import numpy as np

from penname_cell import GATE,LEFT,NEXT,UP,DOWN


def segment(a,b):
    x,y=a
    u,v=b
    n=max(1,math.ceil(math.hypot(u-x,v-y)*4))
    return {(round(x+(u-x)*j/n),round(y+(v-y)*j/n)) for j in range(n+1)}


class Paper:
    def __init__(self,layout,xy):
        self.x,self.y=map(float,xy)
        self.image=np.full((450,800,3),255,np.uint8)
        self.image[:12]=GATE
        self.n=0
        self.down=False
        self.presses=0
        self.pen=set()
        for y in (layout["top"]-26,layout["top"]+139):
            x=layout["left"]
            assert 12<=y<450
            self.image[y,x-4:x+5]=LEFT
            x+=layout["pitch"]
            self.image[y,x-4:x+5]=NEXT
        self.surface=self.image.copy()
        self.prior=None

    def cancel(self):
        self.image[:12]=(100,36,70)
        self.surface[:12]=self.image[:12]

    def frame(self):
        # Restore just the previous pointer patch. All ink persists.
        if self.prior is not None:
            self.surface[self.prior]=self.image[self.prior]
        x,y=round(self.x),round(self.y)
        self.prior=np.s_[y-4:y+5,x-4:x+5]
        self.surface[self.prior]=DOWN if self.down else UP
        return self.surface

    def step(self,command):
        dx,dy,p=map(float,command)
        assert math.hypot(dx,dy)<=6.0001 and 0<=p<=1
        old=(self.x,self.y)
        bias=.04*(-1 if self.n%2 else 1) if dx or dy else 0.
        self.x=max(6.,min(793.,self.x+.98*dx+bias))
        self.y=max(6.,min(443.,self.y+.98*dy-bias))
        prior=self.down
        if self.down:
            self.down=p>.35
        elif p>=.65:
            self.down=True
            self.presses+=1
        if self.down:
            here=(self.x,self.y)
            points=segment(old if prior else here,here)
            self.pen.update(points)
            for x,y in points:
                self.image[y,x]=(18,34,55)
                self.surface[y,x]=(18,34,55)
        self.n+=1
