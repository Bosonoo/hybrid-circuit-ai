"""Two candidate surface currents in one causal circuit. No span labels at use."""
import sys,math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from spotlight_cell import H,D,torch,nn,F,scan,loss
from spotlightr_cell import share

ARMS=("joint","fade","route","split")
PARAMS=(D+1)*2*H+(D+H+1)*4+(H+1)*2


def couple(value,independent):
    if independent:return value
    return value.mean(-1,keepdim=True).expand_as(value)


class Filter(nn.Module):
    def __init__(self):
        super().__init__()
        self.contact=nn.Linear(D,2*H)
        self.control=nn.Linear(D+H,4)
        self.read=nn.Linear(H,2)
        with torch.no_grad():
            self.contact.bias[:H].zero_()
            self.contact.bias[H:].copy_(torch.linspace(-3.,1.,H))
            self.control.bias.copy_(torch.tensor([-1.,0.,math.log(63.),math.log(63.)]))
            self.read.bias.fill_(1.)
        assert sum(p.numel()for p in self.parameters())==PARAMS==8966

    def initial(self,n):
        return (self.contact.weight.new_zeros(n,H),self.contact.weight.new_zeros(n,2,D))

    def controls(self,x,heard,clear,previous,mode,fast=False):
        assert mode in ARMS
        assert x.ndim==3 and x.size(2)==D and x.shape[:2]==heard.shape==clear.shape
        value,rate=self.contact(x).float().chunk(2,-1)
        rate=rate.sigmoid()*heard.unsqueeze(-1)
        carry=(1.-rate).masked_fill(clear.unsqueeze(-1),0.)
        short=scan(carry,rate*value.tanh(),previous,fast)
        signal=self.control(torch.cat((x,short),-1)).float().sigmoid()
        amount,side=signal[:,:,:2].unbind(-1)
        portion=torch.stack((side,1.-side),-1)
        g=(amount*heard).unsqueeze(-1)*portion
        r=couple(signal[:,:,2:],mode in ("fade","split"))
        r=torch.where(heard.unsqueeze(-1),r,1.).masked_fill(clear.unsqueeze(-1),0.)
        d=couple(self.read(short).float().sigmoid(),mode in ("route","split"))
        return short,g,r,d

    def forward(self,x,heard,clear,state,mode,fast=False):
        previous,mem=state
        short,g,r,d=self.controls(x,heard,clear,previous,mode,fast)
        drive=(g/64).unsqueeze(-1)*x.unsqueeze(2)
        hold=r.unsqueeze(-1).expand_as(drive)
        trace=scan(hold.flatten(2).contiguous(),drive.flatten(2),mem.flatten(1),fast)
        sums=trace.reshape_as(drive)
        z=(d.unsqueeze(-1)*sums).sum(2)
        next_state=short[:,-1].contiguous(),sums[:,-1].contiguous()
        return z,next_state,g,r,d


def expanded(g,r):
    """Per-piece, per-sum contributions for observer or practice loss only."""
    future=torch.cat((r[:,1:],torch.ones_like(r[:,:1])),1)
    return g*future.flip(1).cumprod(1).flip(1)


def weight(memory,read):
    return (memory*read[:,None,:]).sum(2)


def feedback(model,x,heard,labels,mode):
    _,g,r,d=model.controls(x,heard,torch.zeros_like(heard),model.initial(len(x))[0],mode)
    w=weight(expanded(g,r),d[:,-1])
    return loss(w,labels,heard)+share(w,labels,heard),w.detach()


def inspect(model,x,heard,mode):
    z,(short,mem),g,r,d=model(x,heard,torch.zeros_like(heard),model.initial(len(x)),mode)
    return z[:,-1],mem,g,r,d[:,-1]
