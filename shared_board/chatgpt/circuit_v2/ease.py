"""A learned motion correction before pressure. No simulator calls or true targets."""
import torch
from torch import nn
import contract as io
from tight_wave import Tight

GAIN=.60


class Ease(Tight):
    width=404

    def __init__(self,seed):
        super().__init__(seed)
        self.align=nn.Linear(self.width,3)
        nn.init.zeros_(self.align.weight)
        nn.init.zeros_(self.align.bias)
        self.bypass=False

    def pattern(self,st,p):
        return 2.*st.charges.v4-1.

    def bridge(self,obs,st,p):
        # The 1.35 px stability detector, speed scale and all pressures
        # remain unchanged. Couple the extra movement only in that range.
        # Page retains the first 32 channels and substitutes a readout
        # audit for the tail. Re-evaluate the same physical sensitivities.
        local=(st.retina.centre-obs.cursor).norm(dim=-1)
        near=(1.+(local/1.35).clamp_max(10.).pow(32)).reciprocal()
        slow=(1.+(obs.displacement.norm(dim=1)/.30).pow(8)).reciprocal()
        light=(st.retina.strength/.008).clamp(0.,1.)*obs.fresh.float()
        rival=p.optical[:,23].clamp(0.,1.)
        inner=(1.+(local/2.5).pow(8)).reciprocal()
        open_hand=1.-obs.buttons[:,0]
        return (slow*(1.-near)*light*inner*(1.-rival)*open_hand).clamp(0.,1.)

    def correct(self,pattern):
        prediction=self.align(pattern)
        velocity=GAIN*prediction[:,:2].tanh()
        return velocity,prediction[:,2]

    def tick(self,obs,st,text=None,valid=None,cut=False):
        y,out,p=super().tick(obs,st,text,valid,cut)
        if cut or self.bypass:
            return y,out,p
        weight=self.bridge(obs,out,p)[:,None]
        v,move=self.correct(self.pattern(out,p))
        dx,dy=(v/io.CAP).unbind(1)
        opposed=.5+.5*torch.stack((dx,-dx,dy,-dy),1)
        drive=torch.cat((opposed,move.sigmoid()[:,None]),1)
        changed=y.drives+weight*(drive-y.drives)
        return y._replace(drives=changed),out,p
