"""CUSTODY. Revise only an association, in the writer's own coordinates."""
from pathlib import Path
import sys
import torch
from torch import nn
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))
import rattan_cell as original
from rattan_cell import Writer,w,R,D,WIDTH,LINKS,SENSOR,read
from wicker_cell import FALL,count
from custody_cases import ARMS,SEED

WAIT=6
# A key waits for the same six observations even when its gain reads left only.
LAYOUT=(R*R,R,R,2*WAIT*D,WAIT*R,WAIT*R,WAIT*R,WAIT*R)
SIZE=SENSOR+sum(LAYOUT)+LINKS
assert SIZE==2601


class Permission(nn.Module):
    def __init__(self,i,arm):
        super().__init__()
        assert arm in ARMS[1:]
        self.arm=arm
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(SEED+i)
            width=7*D
            if arm=="gru":
                self.local=nn.GRU(D,4,batch_first=True)
                width=4
            self.project=nn.Linear(width,2)
            nn.init.zeros_(self.project.weight)
            nn.init.zeros_(self.project.bias)
        assert count(self)==(658 if arm=="gru"else 674)

    def forward(self,x):
        # x has 13 consecutive words. Index 6 is the key. No teacher here.
        part=x[...,0:7,:] if self.arm=="early" else x[...,3:10,:]
        if self.arm=="gru":
            _,state=self.local(part.reshape(-1,7,D))
            active=state[0].reshape(*x.shape[:-2],4)
        else:active=part.flatten(-2)
        return 2.*self.project(active).tanh()


def features(region,x,length):
    """Parallel training algebra. Every read depends only on observed words."""
    pos=torch.arange(x.shape[1])
    valid=pos[None]<length[:,None]
    x=x*valid.unsqueeze(-1)
    y,key,write,event=region.local(x)
    view=F.pad(y,(0,0,WAIT,WAIT)).unfold(1,2*WAIT+1,1).transpose(-1,-2)
    strength=region.take(view[:,:,WAIT:WAIT+4].flatten(2)).sigmoid()
    query=(strength*key).sum(1)
    diff=pos[:,None]-pos[None,:]
    lag=FALL**(diff.abs()-1).clamp_min(0).float()
    prior=(lag*(diff>0)) @ event
    later=(lag*((diff<0)&(diff>=-WAIT))) @ event
    weight=(query[:,None]*write).sum(-1,keepdim=True)
    return view,prior*weight,later*weight,query,valid


def parallel(gate,f):
    view,before,after,q,valid=f
    adjustment=gate(view)
    left,right=adjustment.chunk(2,-1)
    reply=((1.+left)*before+right*after).sum(1).tanh()
    penalty=(adjustment.square().mean(-1)*valid).sum()/valid.sum()
    return torch.cat([reply,q.tanh()],1),penalty


class Contact(nn.Module):
    def __init__(self,region,table,gate):
        super().__init__()
        self.region=region
        self.register_buffer("table",table)
        self.register_buffer("fall",FALL**torch.arange(WAIT).float())
        self.gate=gate

    def initial(self,n):
        return self.table.new_zeros(n,SIZE)

    def unpack(self,state):
        m,r,q,words,keys,writes,past,values=state.split(LAYOUT,1)
        return (m.view(-1,R,R),r,q,words.view(-1,2*WAIT,D),
                *[a.view(-1,WAIT,R)for a in (keys,writes,past,values)])

    def step(self,state,x):
        m,r,q,words,keys,writes,past,values=state
        word,key,k,v=self.region.local(x)
        full=torch.cat([words,word[:,None]],1)
        newer=torch.cat([values[:,1:],v[:,None]],1)
        near=(newer*self.fall[None,:,None]).sum(1)
        permission=self.gate(full)
        a,b=permission.chunk(2,-1)
        updated=(1.+a)*past[:,0]+b*near
        attention=self.region.take(full[:,WAIT:WAIT+4].flatten(1)).sigmoid()
        def shift(z,now):return torch.cat([z[:,1:],now[:,None]],1)
        return (m+writes[:,0,:,None]*updated[:,None,:],r*FALL+v,
                q+attention*keys[:,0],full[:,1:],shift(keys,key),
                shift(writes,k),shift(past,r),newer)

    def forward(self,token,previous):
        assert token.shape==(len(previous),1)
        buf=previous.masked_fill((token==0)|(token==1),0.)
        word,listen,pending,held=buf.split([WIDTH,1,sum(LAYOUT),LINKS],1)
        boundary,keep,extra=self.table.index_select(0,token[:,0]).split([1,WIDTH,WIDTH],1)
        complete=boundary.bool() & (word.amax(1,keepdim=True)>0.) & listen.bool()
        if complete.any():
            changed=self.step(self.unpack(pending),word)
            update=torch.cat([a.flatten(1)for a in changed],1)
            pending=torch.where(complete,update,pending)
        begin=token.eq(2)
        if begin.any():
            state=self.unpack(pending)
            for _ in range(WAIT):
                state=self.step(state,torch.zeros_like(word))
            m,_,q=state[:3]
            held=torch.where(begin,read(self.region,m,q),held)
        return torch.cat(((keep*word+extra)*listen,(listen+token.eq(1))*(~begin),pending,held),1)
