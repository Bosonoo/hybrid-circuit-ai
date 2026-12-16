"""R3FOLIOR. Co-activity in unlabelled practice wires two eight-way selectors."""
from pathlib import Path
import sys
import torch
from torch import nn
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from folio_cell import Folio,Potentials,Batch,Unit,SPAN,INKS,vocab

CODE="R3FOLIOR"
WIDTH=dict(CW=70,GW=43)
TAGS=tuple(k+s for s in "123" for k in WIDTH)


def acquire(code,n):
    # Every pair that fires together increases an inhibitory link.
    hot=code.detach().cpu().flatten(0,1)
    x=torch.zeros((len(hot),n)).scatter_(1,hot,1.)
    x[:,:2]=0.
    counts=(x.T @ x).double()
    freq=counts.diag()/len(hot)
    # High response for equally active lines with many exclusive rivals.
    same=(counts==0).double()
    mass=torch.exp(-4.*(8.*freq-1.).abs())*(freq>0.)
    active=mass*(same @ mass/8.).clamp_max(1.)
    common=(same*active) @ same.T
    score=(common*same*active)+n*torch.eye(n)
    team=score.topk(8,dim=1).indices
    bins=torch.zeros((n,n),dtype=counts.dtype).scatter_(1,team,1.)
    # Minimum mean squared deviation from one active line, without labels.
    violation=1.-2.*(bins @ freq)+((bins @ counts)*bins).sum(1)/len(hot)
    i=int(violation.argmin())
    clash=(bins @ bins[i])>0
    j=int(violation.masked_fill(clash,torch.inf).argmin())
    groups=team[[i,j]].sort().values
    return groups,violation[[i,j]]


class Weave(Folio):
    def __init__(self,arm):
        nn.Module.__init__(self)
        w=WIDTH[arm]
        self.arm=arm
        n=len(vocab())+2
        self.emb=nn.Embedding(n,16,padding_idx=0)
        self.cell=Unit(arm[0],68,w)
        self.vote=nn.Linear(w,3)
        self.gain=nn.Parameter(torch.tensor(2.3))
        self.reject=nn.Parameter(torch.tensor(-1.9))
        gen=torch.Generator().manual_seed(357113)
        self.register_buffer("lens",torch.randn(256,24,generator=gen))
        self.register_buffer("axis",torch.zeros(n,2,8))
        with torch.no_grad():
            self.emb.weight.mul_(.28)
            self.vote.bias[1]=.7

    def wire(self,practice):
        terms,loss=acquire(practice,len(self.axis))
        bank=F.one_hot(terms,len(self.axis)).permute(2,0,1)
        self.axis.copy_(bank)
        return dict(residual=loss.tolist(),incidence=terms.tolist())

    def locate(self,code):
        # Per utterance, one token must fire on each bank. Ambiguous
        # contacts get no memory access. There is no run-time search.
        active=self.axis[code].amax(-3)
        enough=active.sum(-1).eq(1).all(-1)
        a,b=active.unbind(-2)
        cross=(a[...,None]*b[...,None,:]).flatten(-2)
        return cross*enough[...,None]

    def parse(self,code,hit,symbols,law="ordinary"):
        # n sessions by t incoming utterances by up to 16 word contacts.
        # A nonzero hit is a name that currently has a live picture.
        n,t,l=code.shape
        assert l==SPAN and hit.shape==code.shape
        use=code.ne(0)
        present=hit.ne(0)
        x=self.emb(code).tanh()
        ctx=F.pad(x,(0,0,1,1))
        total=(x*use[...,None]).sum(-2,keepdim=True).tanh().expand_as(x)
        j=torch.arange(l,device=hit.device).view(1,1,-1).expand_as(hit)
        size=use.sum(-1,keepdim=True)
        flags=torch.stack((present,j==0,j==size-1,code==1),-1)
        test=torch.cat((ctx[:,:,:-2],x,ctx[:,:,2:],total,flags.float()),-1)
        v=self.vote(self.cell(test))
        c,keep,ask=v.unbind(-1)
        aperture=c.masked_fill(~use,-1.e4).softmax(-1)
        place=self.locate(code)
        write=(aperture*keep).sum(-1).sigmoid()
        reply=(aperture*ask).sum(-1).sigmoid()
        if law=="all":
            write=torch.ones_like(write)
        if law=="cut":
            write=torch.zeros_like(write)
        loc=hit[...,None].eq(torch.arange(1,INKS+1,device=hit.device)).float()
        value=loc.amax(-2) @ symbols
        valid=present.sum(-1)==1
        return Potentials(place,write*valid,reply,value)
