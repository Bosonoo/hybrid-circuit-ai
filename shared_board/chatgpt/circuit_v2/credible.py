"""Use optical agreement in the transition, before device proposals.

No variant ID, expected words or sampled error flags enter this layer.
The two familiar font fields and 95 personal contacts already exist.
"""
from collections import namedtuple
import torch
from torch import nn
from backoff import Backoff,Cautious
from linecheck import alignment,voltage
from page import header
from pane_field import HEIGHT,WIDTH
from scriber import brightness


Checked=namedtuple("Checked",Cautious._fields+("doubt",))


def proof(known,bank,signal,coeff):
    familiar=(known[None]-signal[:,None,None,:]).square().sum(-1).amin((1,2))[:,None]
    recent=(bank-signal[:,None,:]).square().sum(-1).amin(1,keepdim=True)
    # Same absolute contact agreement as the previous 8-current print test.
    native=torch.exp(-4000000.*familiar)>=.99
    copied=torch.exp(-4000000.*recent)>=.99
    eligible=voltage(alignment(known,bank),coeff)>=.5
    return native|(copied&eligible)


def integrate(before,page,read,supported):
    charge=before+.5*(1.-before)*(read&~supported)
    return charge*page


class Confidence:
    state_kind=Checked

    def __init__(self,seed):
        super().__init__(seed)
        self.integrity=nn.Parameter(torch.zeros(2),requires_grad=False)

    def initial(self,n):
        x=super().initial(n)
        return self.state_kind(*x,x.held.new_zeros(n,1))

    def dimensions(self,st):
        d=super().dimensions(st)
        d["state"]["doubt"]=1
        return d

    def tick(self,obs,st,text=None,valid=None,cut=False):
        if obs.pixels.shape[-2:]==(HEIGHT,WIDTH):
            obs,lens=self.observe_field(obs,st)
            st=st._replace(lens=lens)
        y,live,packet=super().tick(obs,st,text,valid,cut)
        light=packet.local[:,3:5,0].flatten(1)
        visual=self.compress(brightness(light))
        bank=torch.cat((st.recent.reshape(len(light),64,8),st.extra_ink),1)
        supported=proof(self.known_ink,bank,visual,self.integrity)
        reading=packet.optical[:,34:35]>.5
        page=header(obs.pixels)[:,None]
        doubt=integrate(st.doubt,page,reading&obs.fresh[:,None],supported)
        allow=doubt<.65
        proposal=y._replace(keys=y.keys*allow,modifiers=y.modifiers*allow)
        return y if cut else proposal,self.state_kind(*live,doubt),packet


class Credible(Confidence,Backoff):
    """A direct paired comparison on BACKOFF."""
