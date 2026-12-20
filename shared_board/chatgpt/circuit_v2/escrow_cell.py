"""A decision on owner-turn conductances. Speech, layer voltages and lag remain live."""
import torch
from torch import nn
from book_cell import norm
from book_scan import serial
from weft_cell import alphabet_taps

SIZE=96
EARLY=6


def sense(reader):
    table=reader.net.embedding.weight.detach()
    assert table.shape[1]>=SIZE
    return torch.cat((norm(table)[:,:SIZE],alphabet_taps(reader.codec)[0]),-1)


def pack(tokens):
    return torch.tensor([z+[0]*(max(map(len,tokens))-len(z)) for z in tokens],dtype=torch.long)


class License(nn.Module):
    """Parallel leaky contacts. All are cleared at the onset of a new owner turn."""
    def __init__(self):
        super().__init__()
        self.project=nn.Linear(SIZE+6,2*SIZE)
        self.output=nn.Linear(SIZE,1)
        with torch.no_grad():
            self.project.bias[SIZE:].copy_(torch.linspace(-4.,-1.,SIZE))

    def charges(self,x,s=None):
        if s is None:
            s=x.new_zeros(x.shape[0],SIZE)
        v,k=self.project(x).chunk(2,-1)
        a=torch.sigmoid(k)
        return serial(1.-a,a*torch.tanh(v),s)

    def forward(self,values,tokens):
        sizes=tokens.ne(0).sum(1)
        assert torch.all(sizes>0)
        contact=self.charges(values[tokens])
        out=self.output(contact).squeeze(-1)
        ids=torch.arange(len(out))
        return out[ids,sizes-1],out[ids,sizes.clamp_max(EARLY)-1]


def latch(before,now,n,allow):
    # The first n writable banks from the tail have (store, clock).
    # Preserve live clocks, including the rolling lag. Preserve every other
    # voltage. 'before' represents the committed conductances at turn onset.
    assert allow.dtype==torch.bool and n in (0,1,2)
    tail=list(now)
    for j in range(1,n+1):
        v,c=now[-j]
        old=before[-j][0] if before is not None else torch.zeros_like(v)
        assert v.shape[1]==6144 and v.shape==old.shape
        tail[-j]=(torch.where(allow[:,None],v,old),c)
    return tuple(tail)
