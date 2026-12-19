"""Use a local cursor field on a full display. No cleaner light is supplied."""
import torch
from lantern import Halo
from spectra import Spectra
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
        if getattr(self,"consistent",False):
            # A duplicated frame must look the same while covered. Reusing
            # the observed light must not add a vote for focus or a press.
            old=(view[:,:3]==mark[:,:3]).all(1)
            keep=obs.fresh|old
            return torch.where(keep[:,None,None,None],candidate,crop)
        return torch.where(obs.fresh[:,None,None,None],candidate,crop)


class Lens(Beacon):
    consistent=True

class Bifocal(Lens,Spectra):
    """Same single AXIS contact and same LENS sample, one HALO base."""
