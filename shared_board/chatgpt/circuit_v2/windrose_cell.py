"""Signed retention and paired real-voltage transport in the existing 48-value text sweep."""
from pathlib import Path
import sys,math
sys.path.insert(0,str(Path(__file__).resolve().parent))
import seesaw_cell as base
from seesaw_cell import H,FEATURE,torch,passage,combine
from torch.nn import functional as F
from torch import nn

ARMS=("positive","signed","clock","turn")
B=.75
CAP=.95
S=1-B/CAP
assert H==48


def angle(value):return math.pi*torch.tanh((S/math.pi)*value)


def rotate(u):
    x,y=u[...,::2],u[...,1::2]
    return torch.stack((-y,x),-1).flatten(-2)


def scalar(mode,t):
    # Differences at zero give exactly the old coefficient on both float types.
    if mode=="positive":
        anchor=t.new_tensor(math.log(B/(CAP-B)))
        return B+CAP*((anchor+t).sigmoid()-anchor.sigmoid())
    assert mode=="signed"
    anchor=t.new_tensor(math.atanh(B/CAP))
    return B+CAP*(torch.tanh(anchor+(B/(B+CAP))*t)-anchor.tanh())


def rate(mode,a,w,b,pause=None):
    varying=mode!="clock"
    z=F.linear(a,w).squeeze(-1)if varying else torch.zeros_like(a[...,0])
    if mode in ("clock","turn"):
        alpha=torch.full_like(z,B)
        theta=angle(z)+angle(b)
        if pause is not None:theta=theta+pause*angle(b)
    else:
        alpha=scalar(mode,z+b)
        theta=None
    if pause is not None:alpha=alpha*torch.pow(B,pause)
    return alpha,theta


def exclusive(g):
    # i,j entry multiplies the transmissions strictly between source j and target i.
    t=g.size(1)
    lag=torch.arange(t,device=g.device)
    x=torch.where(lag[:,None]>lag[None,:],g[:,:,None],1.)
    return torch.cat((torch.ones_like(x[:,:1]),x[:,:-1].cumprod(1)),1)


def transport(a,m,alpha,theta=None,nominal=True,reverse=False):
    # The input matrix already excludes padding, punctuation crossings and self.
    if theta is not None and nominal:
        coeff=m
    else:
        coeff=m+.25*(m>0)*(exclusive(alpha)-exclusive(torch.full_like(alpha,B)))
    def apply(matrix,x):
        if reverse:
            # Original sum order, including the reverse direction at initialisation.
            return (matrix.flip((1,2))@x.flip(1)).flip(1)
        return matrix@x
    if theta is None:return apply(coeff,a)
    phase=theta.cumsum(1)
    before=torch.cat((torch.zeros_like(phase[:,:1]),phase[:,:-1]),1)
    diff=before[:,:,None]-phase[:,None,:]
    return apply(coeff*diff.cos(),a)+apply(coeff*diff.sin(),rotate(a))


def serial(a,m,alpha,theta=None):
    # Independent O(t) recurrence, reset before a new span.
    h=torch.zeros_like(a[:,0])
    out=[]
    for j in range(a.size(1)):
        if j:h=h*(m[:,j,j-1:j]>0)
        out.append(h)
        if theta is not None:
            v=theta[:,j:j+1]
            h=h*v.cos()+rotate(h)*v.sin()
        h=h*alpha[:,j:j+1]+.25*a[:,j]
    return torch.stack(out,1)


class Wind(base.Response):
    def __init__(self,mode):
        super().__init__(True)
        assert mode in ARMS
        self.mode=mode
        self.bias=nn.Parameter(torch.zeros(2))
        if mode=="clock":self.register_parameter("weight",None)
        else:self.weight=nn.Parameter(torch.zeros(2,H//2))

    def sweep(self,x,valid,z,pause=None,slow=False,cut=False,measure=False):
        m=passage(x,valid,self.steps,self.style)
        left,right=z.chunk(2,-1)
        if pause is not None:
            assert pause.shape==valid.shape and pause.isfinite().all()and pause.min()>=0
        def travel(a,m,i,wait):
            w=None if self.weight is None else self.weight[i:i+1]
            alpha,theta=rate(self.mode,a,w,self.bias[i],wait)
            if cut:
                if self.mode=="turn":alpha,theta=rate("clock",a,None,self.bias[i],wait)
                elif self.mode=="signed":alpha=alpha.abs()
                else:
                    alpha=torch.full_like(alpha,B)
                    if wait is not None:alpha=alpha*torch.pow(B,wait)
                    theta=None
            if measure:return alpha,theta
            if slow:return serial(a,m,alpha,theta)
            return transport(a,m,alpha,theta,wait is None,i==1)
        l=travel(left,m,0,pause)
        r=travel(right.flip(1),m.transpose(1,2).flip((1,2)),1,
                 None if pause is None else pause.flip(1))
        if measure:return l,r
        return torch.cat((l,r.flip(1)),2)

    def forward(self,obs,cut=False,pause=None,slow=False):
        x,_,valid=obs
        z=self.local(x).tanh()*valid.unsqueeze(2)
        h=self.sweep(x,valid,z,pause,slow,cut)
        rank=self.select(z).squeeze(-1).masked_fill(~valid,-1.e4)
        w=rank.softmax(1).unsqueeze(-1)
        pair=combine(h,z.roll(H//2,2),w,True)
        whole=torch.cat(((w*z).sum(1),4.*pair),1)
        policy=self.intent(whole).log_softmax(-1)
        relation=(w*self.kind(x[:,:,:FEATURE])).sum(1).log_softmax(-1)
        action=torch.cat((policy[:,:2],policy[:,2:]+relation),1)
        site=self.at(z).squeeze(-1)+16.*x[:,:,FEATURE-1]
        return action,rank,site.masked_fill(~valid,-1.e4)


def create(i,arm):
    torch.manual_seed(194983+i*557)
    m=Wind(arm)
    assert sum(p.numel()for p in m.parameters())==7047+(2 if arm=="clock"else 50)
    return m
