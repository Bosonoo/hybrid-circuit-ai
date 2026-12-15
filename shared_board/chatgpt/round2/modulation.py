"""Y1R. The existing word voltages receive one extra, gated feedback current.

There is no additional time step, state variable or output path. Both
arms use the same bounded products and start with small projections.
"""
import torch
from torch import nn
from torch.nn import functional as F
from pulse import Charge,Recurrent

RANK = {"C":256,"G":288}
EXTRA = {"C":256*(480+192+192),"G":288*(472+168+168)}


class Product(nn.Module):
    """No bias on either input. The new current is zero at rest."""
    def __init__(self,source,width,rank):
        super().__init__()
        self.message = nn.Linear(source,rank,bias=False)
        self.voltage = nn.Linear(width,rank,bias=False)
        self.project = nn.Linear(rank,width,bias=False)
        with torch.no_grad():
            self.project.weight.mul_(.01)

    def forward(self,gates,v):
        both = gates*self.voltage(v).tanh()
        return 8.*self.project(both).tanh()


class Driven(Charge):
    off = False

    def forward(self,gates,initial=None,params=None):
        if self.off:
            return super().forward(gates,initial,params)
        params = self.physical() if params is None else params
        w,bias,speed,slope = params
        v = gates.new_zeros(len(gates),self.width) if initial is None else initial
        hot = self.product.message(gates).tanh()
        output = []
        for x,m in zip(gates.unbind(1),hot.unbind(1)):
            active = (v*slope).tanh()
            high,low = F.linear(torch.cat((x,active),1),w,bias).chunk(2,-1)
            d = self.product(m,active)/slope
            # Split a signed imbalance into two nonnegative conductances.
            # Both vanish at zero drive. Include them in the time constant.
            high = high+.5*(d.abs()+d)
            low = low+.5*(d.abs()-d)
            total = high+low
            hold = torch.exp(-speed*total)
            v = hold*v+(1.-hold)*((high-low)/total)
            output.append(v)
        return (torch.stack(output,1)*slope).tanh(),v


class Added(Recurrent):
    off = False

    def forward(self,gates,initial=None,params=None):
        if self.off:
            return super().forward(gates,initial,params)
        h = gates.new_zeros(len(gates),self.width) if initial is None else initial
        g = self.gru
        hot = self.product.message(gates).tanh()
        given = F.linear(gates,g.weight_ih_l0,g.bias_ih_l0)
        output = []
        for x,m in zip(given.unbind(1),hot.unbind(1)):
            rx,ux,nx = x.chunk(3,-1)
            rh,uh,nh = F.linear(h,g.weight_hh_l0,g.bias_hh_l0).chunk(3,-1)
            reset = (rx+rh).sigmoid()
            keep = (ux+uh).sigmoid()
            new = (nx+reset*nh+self.product(m,h)).tanh()
            h = keep*h+(1.-keep)*new
            output.append(h)
        return torch.stack(output,1),h


def expand(net,seed):
    """Preserve all old parameter names and values, for older model checks."""
    layer = net.think
    if hasattr(layer,"product"):
        return
    arm = net.arm
    source = layer.n-layer.width if arm=="C" else layer.gru.input_size
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(937422+seed)
        cls = Driven if arm=="C" else Added
        new = cls(source,layer.width,feedback=True,fast=True)
        if arm=="G":
            # Keep the native parameter storage and strides as supplied.
            new.gru = layer.gru
        else:
            new.load_state_dict(layer.state_dict())
        new.product = Product(source,layer.width,RANK[arm])
    assert sum(x.numel() for x in new.product.parameters())==EXTRA[arm]
    first = next(layer.parameters())
    assert all(v.requires_grad==first.requires_grad for v in layer.parameters())
    net.think = new.to(first).train(layer.training).requires_grad_(first.requires_grad)
