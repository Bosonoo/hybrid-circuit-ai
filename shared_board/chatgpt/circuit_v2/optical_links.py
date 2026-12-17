"""V2ECHO. Local voltage pairs from actual key edges and acknowledged light.

No atlas, task, font or string enters these equations. A teaching bezel
in the owner aperture distinguishes a local, acknowledged calibration
echo from arbitrary light. This is a laboratory surface convention.
The weights stay fixed. 16 x 32 temporary voltages hold 64 x 8 contacts.
"""
import torch
import torch.nn.functional as F

import contract as io
from decouple import Sampled
from page import header,normal


def bezel(device):
    x=torch.arange(8,device=device)
    return ((x[:,None]+x[None])%2).float()


class LocalInk:
    def __init__(self,seed):
        super().__init__(seed)
        g=torch.Generator().manual_seed(7900117)
        self.register_buffer("ink_projection",torch.randn(7,128,generator=g),persistent=False)
        mark=bezel("cpu").flatten()-.5
        self.register_buffer("bezel",F.normalize(mark[None,:]),persistent=False)
        self.block_charge=False

    def compress(self,samples):
        projected=F.linear(normal(samples),self.ink_projection)
        return normal(F.pad(projected,(0,1),value=1.))

    def adapt(self,obs,stroke,st):
        visual=self.compress(stroke)
        bank=st.recent.reshape(len(stroke),64,8)
        similarity=(visual[:,None]*bank).sum(2)
        # Only a very close match drives the reciprocal visual rails.
        # The inactive open-circuit value is zero across all 64 groups.
        conduct=torch.exp(2048.*(similarity-1.).clamp_max(0.))
        size=conduct.sum(1,keepdim=True)
        evoked=self.articulate(F.pad(conduct/size.clamp_min(1.e-6),(1,0)))
        gain=size.clamp_max(1.)*header(obs.pixels)[:,None]
        return stroke+gain*(evoked-stroke)

    def currents(self,obs,p,st):
        x=super().currents(obs,p,st)
        adapted=self.adapt(obs,x[:,64:192],st)
        return torch.cat((x[:,:64],adapted,x[:,192:]),1)

    def write(self,obs,st,light):
        # A physical ordinary key must have gone down since the last tick.
        edge=(obs.keys[:,:io.K]>st.held[:,3:3+io.K]).any(1,keepdim=True)
        mark=light[:,5,0].flatten(1)
        ink=mark-mark.mean(1,keepdim=True)
        alignment=F.linear(normal(ink),self.bezel).square()
        valid=(alignment>.999)&edge&obs.fresh[:,None]&~header(obs.pixels)[:,None]
        contact=self.key_read(obs.keys)[:,1:]*valid
        image=light[:,3:5,0].flatten(1)
        level=image[:,:8].sort(1).values[:,3:4]
        v=self.compress((image-level).abs())
        links=st.recent.reshape(len(image),64,8)
        # A saturated local association. Support a later correction on
        # this physical contact without touching any neighbouring contact.
        changed=links+contact[:,:,None]*(v[:,None]-links)
        return changed.reshape_as(st.recent)

    def tick(self,obs,st,text=None,valid=None,cut=False):
        y,after,packet=super().tick(obs,st,text,valid,cut)
        if cut or self.block_charge:
            return y,after,packet
        current=self.write(obs,st,packet.local)
        return y,after._replace(recent=current),packet


class Echo(LocalInk,Sampled):
    pass
