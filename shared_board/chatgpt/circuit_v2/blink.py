"""How current is the picture? A single change at the key sensory input."""
import torch
from rest_hand import current
from round_trip import RoundTrip


class Coast(RoundTrip):
    """Matched control with the existing REST motion-onset connection."""
    def tick(self,obs,st,text=None,valid=None,cut=False):
        y,after,p=super().tick(obs,st,text,valid,cut)
        if cut:
            return y,after,p
        return y._replace(drives=current(y.drives,obs.fresh,obs.displacement)),after,p


def exposure(values,fresh):
    # In the earlier practice a fresh exposure supplied (4,0).
    # Repeated ones supplied (0,8). Generalise those currents to other
    # repeat intervals without changing absolute age on the visual path.
    assert values.shape==(len(fresh),198)
    age=(~fresh).to(values.dtype)*8.
    return torch.cat((values[:,:197],age[:,None]),1)


class Blink(Coast):
    def currents(self,obs,p,st):
        return exposure(super().currents(obs,p,st),obs.fresh)
