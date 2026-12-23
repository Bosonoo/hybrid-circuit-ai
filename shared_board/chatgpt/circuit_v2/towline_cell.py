"""TOWLINE. One clause beat, then internal passes. No task or answer input."""
import torch
from torch import nn

DRAWS=8


class Through(nn.Module):
    def __init__(self,width,pooled=False):
        super().__init__()
        self.width=width
        self.pooled=pooled
        self.size=width*(width+1)
        random=lambda n:nn.Parameter(torch.randn(width,n)*.08)
        self.drive=random(DRAWS)
        self.relay=random(DRAWS)
        self.query=random(2*DRAWS)
        self.mix=nn.Parameter(torch.zeros(width,width))

    def initial(self,n):
        return self.drive.new_zeros((n,self.width+1,self.width))

    def advance(self,s,x):
        # Unnormalised word presence, per clause. Mirror all edges including
        # the diagonal. Clamp only on saturation, well beyond these requests.
        y=x[:,None]
        bridge=(s[:,1:]+y.transpose(1,2)*y).clamp(max=16.)
        seen=torch.maximum(s[:,:1],y)
        return torch.cat((seen,bridge),1)

    def hear(self,x):
        # Equivalent batched update for a message starting from no current.
        return torch.cat((x.amax(1,keepdim=True),(x.transpose(1,2)@x).clamp(max=16.)),1)

    def read(self,s,one=False):
        seen=s[:,0]
        if self.pooled:
            m=seen[:,:,None]*seen[:,None]
        else:
            m=s[:,1:]
        m=m-torch.diag_embed(m.diagonal(dim1=1,dim2=2))
        a=(m@self.drive.tanh()).tanh()
        b=(m@(a*self.relay.tanh())).tanh()
        q=(seen@self.query).softmax(-1)
        activation=(torch.cat((a,a if one else b),2)*q[:,None]).sum(-1)
        # The shared copy path is present for every word, including function
        # words. The learned transfer sends current to absent output words.
        return 9.*(activation+activation@self.mix)

    def forward(self,x):
        return self.read(self.hear(x))


def count(net):
    return sum(t.numel()for t in net.parameters())


class Plain(nn.Module):
    def __init__(self,width,target):
        super().__init__()
        def cost(k):return 3*k*(width+k+2)+(k+1)*width
        k=min(range(1,width*2),key=lambda j:abs(cost(j)-target))
        self.core=nn.GRUCell(width,k)
        self.head=nn.Linear(k,width)
        self.size=k
        assert count(self)==cost(k)

    def initial(self,n):
        return self.head.weight.new_zeros((n,self.size))

    def advance(self,s,x):
        return torch.where(x.ne(0.).any(1,keepdim=True),self.core(x,s),s)

    def hear(self,x):
        s=self.initial(len(x))
        for v in x.unbind(1):
            s=self.advance(s,v)
        return s

    def read(self,s):
        return self.head(s)

    def forward(self,x):
        return self.read(self.hear(x))
