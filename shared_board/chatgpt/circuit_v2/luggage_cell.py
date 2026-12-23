"""One word stream, bounded local history and two read contacts.
A batch groups identical sensory work. No classifier sees a history index,
template number, requested field, output mask or possible-world labels.
"""
from pathlib import Path
import sys
import math
import torch
from torch import nn
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))
import luggage_cases as c

D=32
H=64
W=24
DECAY=.8
N=len(c.ANS)
INIT=436783


def count(net):return sum(p.numel()for p in net.parameters())


def padded(rows):
    length=max(1,max(map(len,rows)))
    return torch.tensor([list(r)+[0]*(length-len(r))for r in rows],dtype=torch.long)


def packet(stories,questions,book):
    # Index zero is a silent slot. Reusing a sentence's sensory
    # transformation is independent of the rest of each history.
    blocks=[c.lines(t)for t in stories]+[c.lines(q) for group in questions for q in group]
    ids={():0}
    seq=[]
    for lines in blocks:
        seq.append([ids.setdefault(s,len(ids))for s in lines])
    words=padded([c.observed(s,book)for s in ids])
    n=len(stories)
    return words,padded(seq[:n]),padded(seq[n:]).reshape(n,len(questions[0]),-1)


def observe(rows,book):
    return packet([t for t,_,_ in rows],[q for _,q,_ in rows],book)


def responses(rows):
    return torch.tensor([[c.ANS.index(x)for x in a]for _,_,a in rows])


class Sensor(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.lex=nn.Embedding(n+2,W,padding_idx=0)
        # No untrained random word identity. Each unseen contact has
        # the same zero embedding, and still advances the local decay.
        with torch.no_grad():self.lex.weight[1].zero_()
        self.word=nn.Linear(3*W,H*2)
        self.sentence=nn.Linear(H,H)

    def forward(self,words,serial=False):
        x=self.lex(words).tanh()
        mask=words.ne(0)
        lag=F.pad(x[:,:-1],(0,0,1,0))
        if serial:
            trace=x[:,0]*0.
            parts=[]
            for y in lag.unbind(1):
                trace=trace*DECAY+y
                parts.append(trace)
            older=torch.stack(parts,1)
        else:
            t=torch.arange(x.size(1),device=x.device)
            delta=t[:,None]-t[None,:]
            weights=(DECAY**delta.clamp_min(0).float())*(delta>=0)
            older=weights@lag
        sense=torch.cat((x,lag,.5*older),-1)
        v,g=self.word(sense).chunk(2,-1)
        pulses=(v.tanh()*g.sigmoid())*mask.unsqueeze(-1)
        u=pulses.sum(1)if not serial else sum(pulses.unbind(1))
        return self.sentence(u).tanh()


class Path(nn.Module):
    def __init__(self,n,kind):
        super().__init__()
        self.kind=kind
        assert kind in ("relay","repeat","pooled")
        self.sensor=Sensor(n)
        self.update=nn.Linear(H,2*H+3*D+1)
        self.first=nn.Linear(H,D)
        self.again=nn.Linear(H+2*D,D)
        self.say=nn.Sequential(nn.Linear(H+4*D,H),nn.Tanh(),nn.Linear(H,N))
        with torch.no_grad():
            self.update.bias[H:2*H].fill_(-1.7)
            self.update.bias[-D-1:-1].fill_(3.)
        self.size=H+D*D

    def initial(self,n):
        z=self.update.weight.new_zeros
        return z(n,H),z(n,D,D)

    def take(self,current,z,valid):
        old,bank=z
        v,g,k,b,keep,gate=self.update(current).split((H,H,D,D,D,1),-1)
        rate=g.sigmoid()*valid
        h=old+rate*(v.tanh()-old)
        key=F.normalize(k.tanh(),dim=-1,eps=.0001)
        payload=F.normalize(b.tanh(),dim=-1,eps=.0001)
        if self.kind=="pooled":
            deposit=(key.unsqueeze(-1)+payload.unsqueeze(-2))/math.sqrt(2.*D)
        else:deposit=key.unsqueeze(-1)*payload.unsqueeze(-2)
        # One forget fraction per source row, shared across its destinations.
        loss=(1.-keep.sigmoid())*valid
        m=bank*(1.-loss.unsqueeze(-1))+(gate.sigmoid()*valid).unsqueeze(-1)*deposit
        return h,m

    def read(self,z,mode):
        h,m=z
        cue=F.normalize(self.first(h).tanh(),dim=-1,eps=.0001)
        answer=torch.bmm(cue[:,None],m)[:,0]
        nextcue=F.normalize(self.again(torch.cat((h,cue,answer),1)).tanh(),dim=-1,eps=.0001)
        q=cue if self.kind=="repeat"or mode=="repeat"else nextcue
        value=torch.bmm(q[:,None],m)[:,0]
        if mode=="zero":value=value*0.
        return self.say(torch.cat((h,cue,answer,nextcue,value),1))


class Recurrent(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.kind="gru"
        # Match the number of weights of the entire candidate including ear.
        ref=Path(n,"relay")
        self.sensor=ref.sensor
        target=count(ref)-count(self.sensor)
        self.size=min(range(2,256),key=lambda q:abs(3*q*(H+q+2)+(q+1)*N-target))
        self.transition=nn.GRUCell(H,self.size)
        self.say=nn.Linear(self.size,N)
        assert abs(count(self)-count(ref))<.02*count(ref)

    def initial(self,n):return (self.say.weight.new_zeros(n,self.size),)
    def take(self,current,z,valid):
        h,=z
        return (torch.where(valid,self.transition(current,h),h),)
    def read(self,z,mode):return self.say(z[0])


def make(n,i,arm):
    assert i in (1,2,3)and arm in c.ARMS
    torch.manual_seed(INIT+i)
    return Recurrent(n)if arm=="gru"else Path(n,arm)


def advance(net,current,indices,z):
    for index in indices.unbind(1):
        z=net.take(current[index],z,index[:,None].ne(0))
    return z


def prefix(net,x,serial=False):
    words,story,_=x
    senses=net.sensor(words,serial)
    return senses,advance(net,senses,story,net.initial(len(story)))


def answer(net,senses,questions,state,mode="ordinary"):
    a,b,_=questions.shape
    z=tuple(q.repeat_interleave(b,0)for q in state)
    z=advance(net,senses,questions.flatten(0,1),z)
    return net.read(z,mode).view(a,b,N)


def run(net,x,serial=False):
    senses,z=prefix(net,x,serial)
    return answer(net,senses,x[2],z)
