"""CW1. A single pulse update over all words and pauses. No dedicated fields."""
from pathlib import Path
import math
import sys
import torch
from torch import nn
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))
from cascade_data import INPUT
from cascade_model import WIDTH, Cascade, Control

N_LABELS = 4
RANK = 43
ARMS = "CFGP"
NAMES = tuple(k+s for k in ARMS for s in "123")


class PlasticControl(nn.Module):
    """A low rank GRU with the link histories allowed to C.

    The hidden-to-candidate current has an additional term read from
    all the same temporary links. The three gates are otherwise GRU
    reset, carry and candidate. Factorizing the concatenated weight
    tensor makes it possible to match the number of learned scalars.
    """
    def __init__(self):
        super().__init__()
        n = self.width = WIDTH
        self.input = nn.Parameter(torch.empty(RANK,n+INPUT))
        self.gates = nn.Parameter(torch.empty(n*3,RANK))
        self.offset = nn.Parameter(torch.zeros(3*n))
        self.inside = nn.Parameter(torch.zeros(n))
        self.strength = nn.Parameter(torch.full((n,),-1.))
        nn.init.xavier_uniform_(self.input)
        nn.init.xavier_uniform_(self.gates)
        self.answer = nn.Linear(n,N_LABELS)

    def zero(self,x):
        n = self.width
        return x.new_zeros(len(x),n),x.new_zeros(len(x),n,n)

    def physical(self):
        w = self.gates @ self.input
        return w[:,:INPUT],w[:,INPUT:],2.*self.strength.sigmoid()/math.sqrt(self.width)

    def drive(self,x):
        return x

    def read(self,s,p):
        return self.answer(s[0])

    def step(self,state,sensor,params):
        v,m = state
        wx,wh,gain = params
        i,j,k = F.linear(sensor,wx,self.offset).chunk(3,1)
        r,z,h = F.linear(v,wh).chunk(3,1)
        reset = (i+r).sigmoid()
        keep = (j+z).sigmoid()
        memory = torch.bmm(m,(3.*v).tanh().unsqueeze(2)).squeeze(2)
        target = (k+reset*(h+self.inside+gain*memory)).tanh()
        u = (4.*(target-v)).tanh()
        event = .42*u.unsqueeze(2)*u.unsqueeze(1)
        return (keep*v+(1.-keep)*target, .995*(1.-event.abs())*m+event)

    def forward(self,x):
        p,s = self.physical(),self.zero(x[0])
        for e in x.unbind():
            s = self.step(s,e,p)
        return self.read(s,p)


def make(arm,seed):
    assert arm in tuple(ARMS) and seed in (1,2,3)
    torch.manual_seed(530285+seed)
    if arm=="P":
        return PlasticControl()
    net = Control() if arm=="G" else Cascade(arm=="C")
    net.answer = nn.Linear(net.width,N_LABELS)
    return net
