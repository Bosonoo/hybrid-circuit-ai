"""BRIDGEWORK. One owner input, memory current and evolving writer.

The owner text fixture supplies characters and a deterministic encoding of
the same characters. The clause memory expires at a new request. The main
recurrent state keeps all prior inputs and its own issued pieces.
"""
from pathlib import Path
import sys
import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from knotwork_cell import Letters,Plain,read,FULL
from knotwork_cases import FADE,expose
from bridgework_cases import prompt


class Stream:
    """A compact prefix automaton. Unknown character sequences have no contact."""
    def __init__(self,words):
        self.tokens={s:j for j,s in enumerate(words)}
        self.edges=[{}]
        self.done=[-1]
        for name,key in self.tokens.items():
            node=0
            for letter in name:
                if letter not in self.edges[node]:
                    self.edges[node][letter]=len(self.edges)
                    self.done.append(-1)
                    self.edges.append({})
                node=self.edges[node][letter]
            self.done[node]=key

    def initial(self):
        n=len(self.tokens)
        return (0,False,np.zeros(n,np.float32),np.zeros(n,np.float32))

    def portion(self,s,state):
        node,anyword,pending,r=state
        for letter in s.lower():
            if 'a'<=letter<='z':
                node=self.edges[node].get(letter,-1) if node>=0 else -1
                anyword=True
            else:
                idx=self.done[node] if node>=0 else -1
                if idx>=0:
                    r*=np.float32(FADE)
                    r[idx]=1.
                    pending[idx]=1.
                node=0
                if letter in ".!?" and anyword:
                    yield pending
                    pending=np.zeros_like(pending)
                    anyword=False
        yield node,anyword,pending,r

    def streamed(self,net,strings):
        rows=[]
        rates=[]
        for t in strings:
            s=self.initial()
            current=net.initial(1)
            for j in range(0,len(t)+1,5):
                chunk=(t+".")[j:j+5]
                *events,s=self.portion(chunk,s)
                for event in events:
                    current=net.advance(current,torch.from_numpy(event)[None])
            assert not s[1]
            rows.append(current)
            rates.append(s[-1])
        return torch.cat(rows),torch.from_numpy(np.stack(rates))

    def fast(self,net,strings):
        x,r=expose(strings,self.tokens)
        return net.hear(torch.from_numpy(x)),torch.from_numpy(r)


def accept(state,new,live):
    if isinstance(state,tuple):
        return tuple(accept(p,q,live)for p,q in zip(state,new,strict=True))
    return torch.where(live.view((len(live),)+(1,)*(state.ndim-1)),new,state)


def repeat_state(s,n):
    if isinstance(s,tuple):
        return tuple(repeat_state(t,n) for t in s)
    assert torch.is_tensor(s) and s.ndim>=2
    return s.repeat((n,)+(1,)*(s.ndim-1))


class Coupling(nn.Module):
    """One permission per freshly read question. No answer or role label."""
    def __init__(self,words):
        super().__init__()
        self.g=nn.Linear(words*2,1)
        nn.init.zeros_(self.g.weight)
        nn.init.zeros_(self.g.bias)

    def forward(self,features):
        return self.g(features).sigmoid()


class Circuit(nn.Module):
    def __init__(self,author,bank,words,pieces):
        super().__init__()
        self.writer=author
        self.bank=bank
        self.optic=Stream(words)
        self.spelling=Letters(torch.from_numpy(pieces))
        self.count=len(words)
        self.control=isinstance(bank,Plain)
        self.pref=Coupling(self.count)
        self.modes=("off","open","learned","shuffle")+(("one",)if not self.control else ())

    def intake(self,strings,verify=False):
        m,r=self.optic.fast(self.bank,strings)
        if verify:
            alt,level=self.optic.streamed(self.bank,strings)
            torch.testing.assert_close(m,alt,rtol=5e-6,atol=1e-6)
            assert torch.equal(r,level)
        ordinary=read(self.bank,m,r).softmax(1)
        single=read(self.bank,m,r,True).softmax(1) if not self.control else ordinary
        # r>0 exactly identifies presence in these messages at the frozen time scale.
        presence=r.gt(0.).float()
        if not self.control:assert torch.equal(presence,m[:,0])
        return torch.cat((presence,r),1),ordinary,single

    def hear(self,strings,tok,previous=None):
        # In this diagnostic each first request is a fresh independent history.
        # Additional turns may omit reset when all streams have an equal new span.
        x=[prompt(tok,s)for s in strings]
        if previous is not None:
            assert len(set(map(len,x)))==1
            x=[line[1:]for line in x]
        n=max(map(len,x))
        seq=torch.tensor([[0]*(n-len(row))+row for row in x])
        score,tail=self.writer(seq,previous)
        feature,w,u=self.intake(strings)
        return score[:,-1].clone(),(tail,feature,w,u)

    def branches(self,state,sham):
        author,feature,w,u=state
        active=self.pref(feature)
        wrong=sham(feature)
        gain=torch.cat([torch.zeros_like(active),torch.ones_like(active),active,wrong]+
                       ([active]if not self.control else []))
        mass=torch.cat([w,w,w,w]+([u]if not self.control else []))
        return gain,repeat_state(author,len(self.modes)),mass*gain

    def step(self,score,state,k):
        tail,mass=state
        added=self.spelling.add(score,mass,k) if k<self.spelling.last else score
        chosen=added.argmax(1)
        new=self.writer(chosen[:,None],tail)
        survival=mass*(self.spelling.words[:,k][None]==chosen[:,None]) if k<self.spelling.last else mass*0
        return added,chosen,new[0][:,0],(new[1],survival)

    def generate(self,strings,tok,sham,length):
        base,source=self.hear(strings,tok)
        gain,tail,mass=self.branches(source,sham)
        n=len(strings)
        assert torch.isfinite(base).all()
        score=base.repeat(len(self.modes),1)
        live=torch.ones(len(score),dtype=torch.bool)
        ids=torch.full((len(score),length),-1,dtype=torch.long)
        logp=score.new_zeros(len(score),length)
        state=(tail,mass)
        for k in range(length):
            adjusted,ch,after,following=self.step(score,state,k)
            state=accept(state,following,live)
            assert torch.equal(score[:n],adjusted[:n])
            assert torch.isfinite(adjusted).all()
            ids[live,k]=ch[live]
            logp[live,k]=adjusted.log_softmax(1)[live,ch[live]]
            live&=ch.ne(3)
            if not live.any():break
            score=after
        return {arm:(a,b.squeeze(1),lp)for arm,a,b,lp in zip(
            self.modes,ids.split(n),gain.split(n),logp.split(n),strict=True)}


def training_logits(circuit,queries,labels,tok):
    """The author is frozen. Compress identical loss terms for fitting a scalar.

    Columns with no possible spelling current can be summed in log space.
    Keep the correct base probability even if its column lacks a contact.
    """
    letters=circuit.spelling
    feature,choice,_=circuit.intake(queries)
    prompt_ids=[prompt(tok,s)for s in queries]
    k=letters.last
    n=max(map(len,prompt_ids))
    xs=[]
    target=[]
    for row,g in zip(prompt_ids,labels,strict=True):
        short=(g+[-1]*k)[:k]
        xs.append([0]*(n-len(row))+row+[max(0,x)for x in short[:-1]])
        target.append(short)
    y=torch.tensor(target)
    x=torch.tensor(xs)
    output,_=circuit.writer(x)
    raw=output[:,n-1:].contiguous()
    assert raw.shape==(len(x),k,FULL)and torch.isfinite(raw).all()
    powered=raw.index_select(2,letters.terms)
    others=raw.index_fill(2,letters.terms,-torch.inf).logsumexp(2,keepdim=True)
    candidate=torch.cat((powered,others),2)
    bump=[]
    hit=[]
    current=choice
    for j in range(k):
        value=letters.next(current,j)
        active=letters.words[:,j][None]==y[:,j,None]
        bump.append(value)
        hit.append((current*active).sum(1)*letters.gain)
        current=current*active
    delta=F.pad(torch.stack(bump,1),(0,1))
    correct=raw.gather(2,y.clamp_min(0)[:,:,None]).squeeze(-1)
    turn=torch.stack(hit,1)
    want=y.ge(0)
    assert torch.isfinite(delta).all()
    result=feature,candidate,delta,correct,turn,want.float()
    return result,raw,y


def risk(control,feature,base,delta,correct,hit,valid):
    g=control(feature)
    denominator=(base+g[:,:,None]*delta).logsumexp(2)
    loss=denominator-(correct+g*hit)
    return (loss*valid).sum()/valid.sum()
