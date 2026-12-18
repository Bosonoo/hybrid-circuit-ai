"""A motor efference copy on top of the measured-speed response.

No access to target location, application identity or future motion.
No extra state. Only pressure that has not yet made contact can fall.
"""
import torch
from contract import speed
from desk import currents
from rejoin import Rejoin
from steady import gain,regulate


def intention(drives,coeff):
    amplitude=speed(drives).norm(dim=1,keepdim=True)
    proposed=amplitude*(drives[:,4:5]>=.5)
    return gain(torch.zeros_like(proposed),proposed,coeff)


class Lead(Rejoin):
    def tick(self,obs,st,text=None,valid=None,cut=False):
        y,state,packet=super().tick(obs,st,text,valid,cut)
        if cut:
            return y,state,packet
        open_path=(st.arm.routing>.5)&(currents(state)[5]>.5)
        voltage=intention(y.drives,self.settle)
        pressure=regulate(obs.buttons,y.pressure,voltage,open_path)
        return y._replace(pressure=pressure),state,packet
