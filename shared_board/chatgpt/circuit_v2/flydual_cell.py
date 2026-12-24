"""FLYDUAL. Local two-contact reader and one pair of tied holder fields."""
import torch
from torch import nn
from torch.nn import functional as F
import flydual_cases as d
import flytale_cell as base

KINDS=("rc","gru")
ARMS=("sum","product","current")
D=8
EYE=d.V+2
RC=16
OUT=8   # local assignment, pair, four kinds, content and query

def count(h,f):
    return (EYE+1)*D*2+(D+EYE+h+(1 if f=="rc"else 2))*h*(2 if f=="rc"else 3)+(h+1)*OUT

GRU=min(range(1,24),key=lambda h:abs(count(h,"gru")-count(RC,"rc")))


def sense(x):
    generic=torch.where(x<=6,(x>0).long(),x-5)
    words=F.one_hot(generic,d.V+1)[...,1:].float()
    # Name contact, for a particular person, and container contact, for a particular site.
    who=(x[...,None]==torch.arange(1,7,device=x.device))
    site=torch.stack([(x==d.IDX[a])|(x==d.IDX[a+"s"])for a in d.WHICH],-1)
    return torch.cat((words[...,None,None,:].expand(-1,-1,2,6,-1),
                who[:,:,None,:,None].expand(-1,-1,2,-1,-1),
                site[:,:,:,None,None].expand(-1,-1,-1,6,-1)),-1)


class Reader(nn.Module):
    def __init__(self,i,f,arm):
        super().__init__()
        assert i in (1,2,3)and f in KINDS and arm in ARMS
        torch.manual_seed(214087+i)
        self.arm,self.family=arm,f
        self.h=h=RC if f=="rc"else GRU
        self.trace=nn.Linear(EYE,2*D)
        self.cell=nn.Linear(D+EYE+h,2*h)if f=="rc"else nn.GRUCell(D+EYE,h)
        self.out=nn.Linear(h,OUT)
        self.width=12*(D+h)
        self.n=sum(v.numel()for v in self.parameters())
        assert self.n==count(h,f)

    def flow(self,x,start=None):
        t,b=x.shape
        words=sense(x)
        # Hold the two local voltages exactly without a new symbol. The memory fields
        # below always receive the full sequence, including all blank ticks.
        z=words.reshape(t,12*b,EYE)
        h=z.new_zeros((12*b,self.h+D))if start is None else start.reshape(12*b,self.h+D)
        active=(x>0)[:,:,None].expand(-1,-1,12).reshape(t,12*b,1)
        v,u=self.trace(z).tanh().chunk(2,-1)
        hidden,old=h.split((self.h,D),1)
        trace=[]
        for stimulus,now,pre,let in zip(z,u,v,active,strict=True):
            prev=pre if self.arm=="current"else old
            link=(now+prev)*.5 if self.arm=="sum"else now*prev
            eye=torch.cat((stimulus,link),-1)
            if self.family=="rc":
                k,n=self.cell(torch.cat((eye,hidden),1)).chunk(2,-1)
                nxt=hidden+k.sigmoid()*(n.tanh()-hidden)
            else:nxt=self.cell(eye,hidden)
            hidden=torch.where(let,nxt,hidden)
            old=torch.where(let,pre,old)
            trace.append(torch.cat((hidden,old),-1))
        hist=torch.stack(trace).reshape(t,b,2,6,-1)
        y=self.out(hist[...,:self.h])
        contacts=torch.cat((y[...,0],y[...,1],y[...,2:6].mean(-2)),dim=-1)
        signs=y[...,6].mean(-1)
        query=y[...,7].mean((-2,-1))
        return (contacts,signs,query),hist.flatten(2)


def loss(x,want,key,ask,z):
    raw,signs,q=z
    local=F.binary_cross_entropy_with_logits(raw[...,:12],want[...,:12],reduction="none").mean(-1)
    ce=F.cross_entropy(raw[...,12:].reshape(-1,4),want[...,12:].argmax(-1).flatten(),
                         reduction="none").reshape(raw.shape[:3])
    motion=ce+local*3
    tick=x>0
    changed=want[...,15].amin(-1)==0
    word=(motion[changed].mean()+motion[tick&~changed].mean())*.5
    # No owner from the simulator is exposed, even as a label here.
    written=key>=0
    asknow=ask>=0
    talk=F.binary_cross_entropy_with_logits(q,asknow.float(),reduction="none")
    gate=(talk[asknow].mean()+talk[tick&~asknow].mean())*.5
    a=F.binary_cross_entropy_with_logits(signs[written],key[written].float())
    b=F.binary_cross_entropy_with_logits(signs.mean(-1)[asknow],ask[asknow].float())
    return torch.stack((word,gate,a*.5,b*.5))


def emit(x,z):
    raw,s,q=z
    blank=x==0
    contacts=base.contacts(raw)
    mute=torch.zeros_like(contacts)
    mute[...,15]=1.
    actual=torch.where(blank[...,None,None],mute,contacts)
    return actual,(s>=0).long(),(q>=0)&~blank,(s.mean(-1)>=0).long()


def integrate(holder,events,start=None):
    """Single recurrent scan. The holder sees the reader's contacts, never the text."""
    w,sign,ask,want=events
    t,b=w.shape[:2]
    e=holder.width
    traces=None if start is None else start[:,:2*e].reshape(b*2,e)
    content=w.new_zeros((b,2))if start is None else start[:,2*e:]
    response,h=holder.flow(w.reshape(t,b*2,16),traces)
    h=h.reshape(t,b,2,e)
    marks=[]
    assert sign.shape==(t,b,2)and ask.shape==(t,b)
    send=2*sign-1
    for a,s in zip(w,send,strict=True):
        content=torch.where(a[...,12].bool(),s.float(),content)
        marks.append(content)
    identity=torch.stack(marks)
    state=torch.cat((h.flatten(2),identity),-1)
    p=response.reshape(t,b,2,6)
    score,person=p.topk(2,dim=-1)
    certain=(score[...,0]-score[...,1])>1e-6
    owners=torch.where(certain,person[...,0],-1)
    # A tie or an unmatched query cannot be credited. A proposal with
    # uncertain identity is still recorded as an attempt.
    select=identity==(2*want[...,None]-1).float()
    one=select.sum(-1)==1
    choice=(select.long()*owners).sum(-1)
    output=torch.where(ask&one,choice,-1)
    return output,owners,state


def observed(holder,x,z,start=None):
    evt=emit(x,z)
    out,owners,state=integrate(holder,evt,start)
    return out,owners,state,evt


def scan(reader,holder,x,start=None):
    first=tail=None
    if start is not None:first,tail=start.split((reader.width,2*holder.width+2),-1)
    z,h=reader.flow(x,first)
    out,owners,state,evt=observed(holder,x,z,tail)
    return out,owners,torch.cat((h,state),-1),evt,z
