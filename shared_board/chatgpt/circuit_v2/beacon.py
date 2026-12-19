"""Use a local cursor field on a full display. No cleaner light is supplied."""
import torch
from lantern import Halo
import mark_field
import mark_near
import fibre


class Beacon(Halo):
    def observed_mark(self,obs,light):
        peaks=mark_field.candidates(light,self.marker)
        return mark_near.locate(light,peaks,obs.cursor)

    def observed_patch(self,obs,view,mark):
        crop=self.patch(obs.pixels,view)
        candidate=fibre.repair(crop,view,mark,obs.cursor)
        return torch.where(obs.fresh[:,None,None,None],candidate,crop)
