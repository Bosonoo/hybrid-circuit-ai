"""PARCEL. Single event-clock transition with optional temporary contacts.

The answer has a fixed three-character format. There is no external table of
words or roles. Each character in the first three positions of *every* word
has a direct path into one of two learned write mixtures. The ordinary GRU gets
these same two mixtures as inputs. Readouts see the state before a final commit.
"""
import torch
from torch import nn
from torch.nn import functional as F
from typing import NamedTuple


FORMS=tuple(a+b+c for a in "FP" for b in "RD" for c in "14")+("GP4","GRU")
LANES=64
CHARGE=96


class State(NamedTuple):
    slow:torch.Tensor
    bank:torch.Tensor
    commits:torch.Tensor


def conduct(raw,product):
    """Unit-length positive contacts. Learned factors, no fixed row identities."""
    if product:
        a,b=(raw.reshape(*raw.shape[:-1],2,8,4).sum(-1)*.5).unbind(-2)
        ab=F.softplus(a).unsqueeze(-1)*F.softplus(b).unsqueeze(-2)
        raw=ab.flatten(-2)
    else:
        raw=F.softplus(raw)
    return F.normalize(raw,dim=-1,eps=1e-6)


def charge(bank,keys,gains,values,delta):
    # One joint update evaluated at old bank values. The two gated unit
    # contacts have sum of eigenvalues below 2. No ordering of contacts.
    if delta:
        error=values-torch.bmm(keys,bank)
        return bank+torch.bmm(keys.transpose(1,2),gains*error)
    flow=keys*gains
    mass=flow.sum(1).unsqueeze(-1)
    return (1-mass.clamp(max=1))*bank+torch.bmm(flow.transpose(1,2),values)/mass.clamp(min=1)


class Listener(nn.Module):
    def __init__(self):
        super().__init__()
        self.letters=nn.Embedding(10*32,32)
        self.register_buffer("places",32*torch.arange(10))
        self.register_buffer("identity",F.pad(torch.eye(32),(0,0,1,0)))
        self.local=nn.Linear(96,64)
        self.meter=nn.Linear(64,4,bias=False)

    def forward(self,x):
        b,t=x.shape[:2]
        rows=x.long().flatten(0,1)
        present=rows[...,0]>0
        vec=(self.letters(rows+self.places)*(rows>0).unsqueeze(-1)).sum(-2)*.5
        lane=F.pad(vec,(0,0,1,1))
        z=torch.cat((lane[:,:-2],vec,lane[:,2:]),-1)
        features=F.silu(self.local(z))
        selection=self.meter(features).transpose(1,2)
        weights=selection.masked_fill(~present[:,None],-1e4).softmax(-1)
        glyphs=self.identity[rows[...,:3]].flatten(-2)
        payload=torch.bmm(weights[:,:2],glyphs)
        cues=torch.bmm(weights[:,2:],features)
        return cues.reshape(b,t,128),payload.reshape(b,t,2,96)


class Voltage(nn.Module):
    """Two conductances to opposite rails and a learned integration time."""
    def __init__(self):
        super().__init__()
        self.stimulus=nn.Linear(224,192)
        self.loop=nn.Linear(64,192)
    def forward(self,x,h):
        top,base,clock=F.softplus(self.stimulus(x)+self.loop(h)).chunk(3,dim=1)
        total=top+base+1e-5
        dest=(top-base)/total
        return h+(1-torch.exp(-clock*total))*(dest-h)


class Parcel(nn.Module):
    def __init__(self,form):
        super().__init__()
        assert form in FORMS
        self.form=form
        self.plain=form=="GRU"
        self.product=form[0] in "PG"
        self.delta=form[1]=="D" or form=="GP4"
        self.after=4 if self.plain else int(form[-1])
        self.width=73 if self.plain else 64
        self.listener=Listener()
        if self.plain:
            self.cell=nn.GRUCell(320,self.width)
            self.out=nn.Linear(self.width,96)
        else:
            self.cell=nn.GRUCell(224,64) if form=="GP4" else Voltage()
            self.address=nn.Linear(192,194)

    def start(self,b):
        make=next(self.parameters()).new_zeros
        return State(make((b,self.width)),make((b,0 if self.plain else 64,96)),make((b,1)))

    def event(self,stim,values,state):
        h,m,n=state
        if self.plain:
            x=torch.cat((stim,values.flatten(1)),1)
            for _ in range(4):
                h=self.cell(x,h)
            return State(h,m,n),self.out(h)
        # Address, gates and output all see the same pre-contact state.
        read=h.new_zeros((len(h),96))
        for tick in range(1,5):
            h=self.cell(torch.cat((stim,read),dim=1),h)
            ctrl=self.address(torch.cat((stim,h),dim=1))
            slots=conduct(ctrl[:,:192].reshape(-1,3,64),self.product)
            read=torch.bmm(slots[:,2:],m).squeeze(1)
            if tick==self.after:
                gains=.99*torch.sigmoid(ctrl[:,192:]).unsqueeze(-1)
                m=charge(m,slots[:,:2],gains,values,self.delta)
                n=n+1
        return State(h,m,n),read*12.

    def advance(self,x,state,fresh=True):
        # Repeated frames do not tick the language clock or emit another name.
        if not fresh:
            return state,state.slow.new_zeros((len(state.slow),3,26))
        stream,values=self.listener(x)
        for cue,val in zip(stream.unbind(1),values.unbind(1)):
            state,logits=self.event(cue,val,state)
        return state,logits.reshape(-1,3,32)[:,:,:26]

    def forward(self,x):
        return self.advance(x,self.start(len(x)))[1]
