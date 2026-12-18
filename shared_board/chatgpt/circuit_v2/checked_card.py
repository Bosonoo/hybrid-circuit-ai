"""Inhibit the existing key aperture on unsupported or time-expired evidence."""
import torch
from linecheck import alignment,voltage
from page import header
from relay import Relay
from scribe import banner,found
from scriber import brightness,support


def permitted(bank,known,coeff,certain,established,fresh):
    # The alignment comparison is across the whole alphabet. It does not
    # ensure correct bindings for any particular key.
    familiar=voltage(alignment(known,bank),coeff)>=.5
    return certain&(established|familiar)&fresh[:,None]


class CheckedCard(Relay):
    def __init__(self,seed):
        super().__init__(seed)
        self.trust_card=torch.nn.Parameter(torch.zeros(2),requires_grad=False)

    def currents(self,obs,p,st):
        t=super().currents(obs,p,st)
        ink=p.local[:,3:5,0].flatten(1)
        bank=torch.cat((st.recent.reshape(len(ink),64,8),st.extra_ink),1)
        light=self.compress(brightness(ink))
        _,unique,native=support(light,self.known_ink,bank)
        valid=permitted(bank,self.known_ink,self.trust_card,unique,native,obs.fresh)
        page=header(obs.pixels)[:,None]
        copy=found(banner(obs.pixels[:,0]),self.source_mark)
        single=(self.alignment(t)>.99)&~page&~copy
        # A current can take power away, never add it. The ordinary hand,
        # including its Shift and release timing, still generates events.
        high=t[:,:64]*(~single|valid)
        return torch.cat((high,t[:,64:]),1)
