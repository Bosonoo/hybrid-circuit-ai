"""BRIDLE. One causal leaky state scales a frozen paired read residual."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from bridle_cases import RATES
from buckle_cell import torch,nn,trace,Current,D


class Admit(nn.Module):
    def __init__(self,reader,speed):
        super().__init__()
        self.reader=reader.requires_grad_(False)
        self.h=RATES[speed]
        self.w=nn.Linear(D,1,bias=False)
        nn.init.zeros_(self.w.weight)
        self.bias=nn.Parameter(torch.zeros(1))
        assert sum(v.numel()for v in self.parameters()if v.requires_grad)==129

    def initial(self,n):
        base=self.reader.initial(n)
        return torch.cat((base,base.new_zeros(n,1)),1)

    def activity(self,x,live,prior,clear=None):
        return trace(self.w(x),self.h,prior,live,clear)

    def forward(self,x,live,prior=None,clear=None):
        if prior is None:prior=self.initial(len(x))
        q,s=self.reader(x,live,prior[:,:-1].contiguous(),clear)
        z=self.activity(x,live,prior[:,-1:].contiguous(),clear)
        gate=(2.*torch.sigmoid(z+self.bias)).clamp_max(1.)
        return q*gate,torch.cat((s,z),2)
