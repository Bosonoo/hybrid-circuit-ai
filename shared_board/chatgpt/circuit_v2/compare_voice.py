"""A differential connection into the existing 96-cell speaking population."""
import torch
from torch import nn
from torch.nn import functional as F
from core import VOCAB
from speak_light import Voice,NEURONS


MORE=4


def contrast(offer,original,question):
    return torch.cat((2.*question,4.*(offer-original)*question),1)


def sense(mode,rgb,feedback,difference):
    return torch.cat((2.*mode,4.*(rgb-.5),3.*feedback,difference),1)


class Comparison(Voice):
    def __init__(self):
        super().__init__()
        self.links=nn.Linear(NEURONS+VOCAB+5+MORE,2*NEURONS)

    @torch.no_grad()
    def receive(self,earlier):
        self.links.weight.zero_()
        self.links.weight[:,:-MORE].copy_(earlier.links.weight)
        self.links.bias.copy_(earlier.links.bias)
        self.outlet.load_state_dict(earlier.outlet.state_dict())

    def forward(self,v,role,rgb,feedback,difference):
        x=torch.cat((v,sense(role,rgb,feedback,difference)),1)
        high,low=F.softplus(self.links(x)).chunk(2,1)
        rate=high+low+1.e-5
        equilibrium=(high-low)/rate
        return v+(equilibrium-v)*(-torch.expm1(-rate))
