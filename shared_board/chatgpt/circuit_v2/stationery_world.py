"""Two ways of replying. Only a released icon click can switch surfaces."""
from doorway_world import Menu
from penname_world import Paper
from keyway_world import PAPER

class Tools(Menu):
    def __init__(self,bank,d,xy,which,view,layout):
        super().__init__(bank,d["reply"].copy(),d["requests"][which],view,xy)
        self.grid=layout
        self.paper=None

    def render(self):
        out=super().render()
        if self.opened<0 and not self.withdrawn and not self.done:
            for (x,y),n in zip(self.tiles,self.labels,strict=True):
                out[y-16:y+17,x-61:x+60]=PAPER
                self.label(out,x-57,y-8,("Write by hand","Chat keyboard","Files")[n])
        return out

    def click(self,key):
        first=self.opened<0
        super().click(key)
        if first and self.opened==0:
            self.paper=Paper(self.grid,(self.x,self.y))

    def frame(self):
        return self.paper.frame() if self.paper is not None else super().frame()

    def step(self,signal):
        assert self.paper is None
        super().step(signal)
