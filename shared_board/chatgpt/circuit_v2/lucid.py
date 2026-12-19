"""Apply the ribbon contrast measurement before ambiguous matches inhibit search."""
from lantern import Halo
from ribbon_optics import vertical
from unique_light import field,moments


def confidence(pixels,cursor,offer,weights,contrast):
    normal=field(pixels,offer)
    response=vertical(pixels,normal) if contrast else normal
    evidence=moments(response[:,:16,10:74],cursor)
    return (evidence @ weights).sigmoid()


class Lucid(Halo):
    def confidence(self,obs,st):
        return confidence(obs.pixels,obs.cursor,st.pause.talk.offer[:,1:],self.isolated,True)
