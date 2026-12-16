"""R3FOLIO. One addressable 64 by 24 mutable head for all design preferences."""
from pathlib import Path
import sys
from typing import NamedTuple
import torch
from torch import nn
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from gesture_model import Unit
from folio_words import vocab,Batch,INKS,SPAN,UNKNOWN,SILENT

CODE="R3FOLIO"
TAGS=tuple(k+s for s in "123" for k in ("CP","GP","CF","GF"))
WIDTH=dict(CP=63,GP=41,CF=52,GF=37)


class Potentials(NamedTuple):
    place:torch.Tensor
    write:torch.Tensor
    ask:torch.Tensor
    value:torch.Tensor


class Folio(nn.Module):
    def __init__(self,arm):
        super().__init__()
        w=WIDTH[arm]
        self.arm=arm
        self.split=arm[1]=="P"
        self.emb=nn.Embedding(len(vocab())+2,16,padding_idx=0)
        self.cell=Unit(arm[0],68,w)
        self.vote=nn.Linear(w,6+(16 if self.split else 64))
        self.gain=nn.Parameter(torch.tensor(2.3))
        self.reject=nn.Parameter(torch.tensor(-1.9))
        gen=torch.Generator().manual_seed(357113)
        self.register_buffer("lens",torch.randn(256,24,generator=gen))
        with torch.no_grad():
            self.emb.weight.mul_(.28)
            self.vote.bias[3]=.7

    def encode_photos(self,picture):
        # The name points at an existing photo. A fixed random projection
        # gives the photo a 24-channel content code, independent of its slot.
        return F.normalize(picture @ self.lens,dim=-1,eps=1.e-6)

    def start(self,n):
        return self.lens.new_zeros(n,64,24)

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
        a,b,c,keep,ask,pick=v[:,:,:,:6].unbind(-1)
        def choose(logits):
            return logits.masked_fill(~use,-1.e4).softmax(-1)
        def mix(p,v):
            return (choose(p)[...,None]*v).sum(-2)
        u,z=v[:,:,:,6:].chunk(2,-1)
        left,right=mix(a,u),mix(b,z)
        if self.split:
            first,second=left.softmax(-1),right.softmax(-1)
            place=(first[...,None]*second[...,None,:]).flatten(-2)
        else:
            place=torch.cat((left,right),-1).softmax(-1)
        aperture=choose(c)
        write=(aperture*keep).sum(-1).sigmoid()
        reply=(aperture*ask).sum(-1).sigmoid()
        if law=="all":
            write=torch.ones_like(write)
        if law=="cut":
            write=torch.zeros_like(write)
        if law=="winner":
            place=F.one_hot(place.argmax(-1),64).to(x.dtype)
        # Only a live input contact can supply a picture. No utterance
        # role, preference key, word position or time label arrives here.
        alpha=pick.masked_fill(~present,-1.e4).softmax(-1)*present
        loc=hit[...,None].eq(torch.arange(1,INKS+1,device=hit.device)).float()
        value=(alpha[...,None]*loc).sum(-2) @ symbols
        return Potentials(place,write*present.any(-1),reply,value)

    def read(self,heard,symbols):
        score=heard @ symbols.transpose(-2,-1)
        refusal=self.reject.sigmoid()+torch.zeros_like(score[:,:,:1])
        return self.gain.clamp(1.,4.).exp()*torch.cat((score,refusal),-1)

    def stream(self,old,pulse,symbols):
        # No outside index, dictionary, raw words or history at recall.
        goal=pulse.place @ old
        step=pulse.write[...,None]*pulse.place
        new=torch.lerp(old,pulse.value,step.transpose(1,2))
        return new,self.read(goal,symbols)

    def parallel(self,pulse,symbols):
        # Exact past contributions for gradient calculation, with a 1e-6
        # ceiling on a full erase. Compare against ordinary serial stepping.
        k,w,ask,v=pulse
        count=k.shape[1]
        a=w[...,None]*k
        running=torch.log1p(-a.clamp(max=1.-1.e-6)).cumsum(1)
        prev=F.pad(running[:,:-1],(0,0,1,0))
        decay=prev[:,:,None,:]-running[:,None,:,:]
        seen=torch.ones(count,count,dtype=torch.bool,device=k.device).tril(-1)
        remain=decay.masked_fill(~seen[None,:,:,None],-torch.inf).exp()
        mix=(remain*k[:,:,None,:]*a[:,None,:,:]).sum(-1)
        return self.read(mix @ v,symbols)

    def forward(self,data):
        pictures=self.encode_photos(data.pictures)
        pulse=self.parse(data.code,data.hit,pictures)
        reply=self.parallel(pulse,pictures)
        target=data.target
        active=target.ne(SILENT)
        cost=F.cross_entropy(reply.transpose(1,2),target,ignore_index=SILENT)
        wait=F.binary_cross_entropy(pulse.ask,active.float())
        accuracy=((reply.argmax(-1)==target)&active).sum()/active.sum().clamp_min(1)
        return cost+wait,accuracy.detach()
