"""Open three-panel drawing surface, with calibration and no target picture."""
import numpy as np
from penname_world import Paper
from penname_cell import GATE,LEFT,NEXT


class Strip(Paper):
    def __init__(self,layout):
        self.x,self.y=map(float,(layout["x"],layout["y"]))
        self.image=np.full((450,800,3),(255,252,241),np.uint8)
        self.image[:12]=GATE
        self.n=self.presses=0
        self.down=False
        self.pen=set()
        x=layout["center"]
        cy=layout["row"]
        p=layout["pitch"]
        for y in (cy-146,cy+146):
            self.image[y,x-4:x+5]=LEFT
            self.image[y,x+p-4:x+p+5]=NEXT
        for i in range(3):
            xx=x+p*i
            l,r=xx-p//2+4,xx+p//2-4
            u,v=cy-111,cy+111
            edge=(118,130,135)
            self.image[[u,v],l:r+1]=edge
            self.image[u:v+1,[l,r]]=edge
        self.surface=self.image.copy()
        self.prior=None
