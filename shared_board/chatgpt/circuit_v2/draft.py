"""Spatial excitation from a visually learned request and integrated motion.

All inputs to this module come from the one circuit state or observation.
No rendering from the simulator, words, coordinates of targets or evaluator
are imported. Only the circuit's own input currents change. The camera,
canvas and the physical command interface remain untouched.
"""
import math
import torch
from torch import nn
import torch.nn.functional as F

from affirm import Affirm,AffirmEye
from page import header
from weave import M,GAIN
from word_contact import identify,unpack,D


UNIT=36.


def contacts(x):
    return x[:,M:-1]/(GAIN*math.sqrt(M-1))


class DraftEye(AffirmEye):
    def __init__(self):
        super().__init__()
        self.intent=nn.Linear(M-1,8,bias=False)
        nn.init.zeros_(self.intent.weight)
        self.intent.requires_grad_(False)

    def plan(self,x):
        energy=self.intent(contacts(x))
        strength=((energy[:,:1]-.6)*5.).clamp(0.,1.)
        # A recognised refusal can veto, never stimulate.
        strength=strength*((1.5-x[:,-1:])*4.).clamp(0.,1.)
        unit=F.normalize(energy[:,1:3],dim=1,eps=1.e-6)
        extent=UNIT*energy[:,3:4].clamp(0.,1.5)
        return strength,unit*extent,energy[:,4:]

    def evidence(self,x):
        inherited=super().evidence(x)
        gain,_,new=self.plan(x)
        return inherited+gain*(new-inherited)


class Draft(Affirm):
    def __init__(self,seed):
        super().__init__(seed)
        self.retina=DraftEye()
        self.return_gain=nn.Parameter(torch.zeros(2),requires_grad=False)
        self.register_buffer("strip",torch.arange(128).float(),persistent=False)
        self.cut_field=False
        self.cut_motion=False

    def focus(self,obs,st):
        x,_,_,ready,_=unpack(st.retina)
        strength,offset,_=self.retina.plan(x)
        owner=identify(obs.pixels[:,1,:8,:8].flatten(1))
        enabled=owner&~header(obs.pixels)[:,None]&obs.fresh[:,None]
        return strength*enabled*ready,offset

    def redirect(self,obs,st):
        original=super().redirect(obs,st)
        strength,_=self.focus(obs,st)
        return torch.maximum(original,strength[:,0]*obs.buttons[:,0])

    def integrate(self,obs,st,gain):
        previous=st.slow.flatten(1)[:,D:D+2]
        contact=obs.buttons[:,:1]*st.held[:,:1]
        return (contact*(previous+obs.displacement)*gain).clamp(-128.,128.)

    def excite(self,obs,gain,offset,total):
        # Charge a compact, paired 2D receptive field, preserving relative
        # subpixel mass. No target is inserted into a rendered observation.
        correction=0. if self.cut_motion else self.return_gain[1]
        relative=self.return_gain[0]*obs.buttons[:,:1]*offset+correction*total
        focus=obs.cursor+relative
        pair=(3.-(self.strip-focus[:,:,None]).abs()).clamp(0.,1.)
        pulse=pair[:,1,:,None]*pair[:,0,None,:]*gain[:,:,None]
        if self.cut_field:
            pulse=pulse*0.
        r,g,b=obs.pixels.unbind(1)
        return torch.stack((r+pulse*(.9-r),g,b+pulse*(.1-b)),1)

    def tick(self,obs,st,text=None,valid=None,cut=False):
        if cut:
            return super().tick(obs,st,text,valid,cut)
        gain,offset=self.focus(obs,st)
        total=self.integrate(obs,st,gain)
        stimulus=self.excite(obs,gain,offset,total)
        out,after,p=super().tick(obs._replace(pixels=stimulus),st,text,valid,cut)
        flat=after.slow.flatten(1)
        # The old 1,024 colour contacts are left alone. Two previously
        # unused voltages integrate displacement since actual pen down.
        changed=torch.cat((flat[:,:D],total,flat[:,D+2:]),1)
        return out,after._replace(slow=changed.reshape_as(after.slow)),p
