"""SECONDPOST. Learned post conductance and one bounded relationship field.

The state has no post number or strings. No role, edit label, answer
type or answer list is an argument of touch. No output is sent here.
"""
from hashlib import sha256
import torch
from torch import nn
import numpy as np
from knotwork_cases import expose
from towline_cases import clauses


def lane(w):
    return sha256(w.encode("ascii")).digest()[0]


def encode(texts,words,order=True):
    x,r=expose(texts,words)
    features=np.zeros((len(texts),512),np.float32)
    for j,t in enumerate(texts):
        for sentence in clauses(t):
            for w in sentence:
                features[j,lane(w)]=1
                if not order:features[j,256+lane("!"+w)]=1
            if order:
                for u,v in zip(sentence,sentence[1:]):
                    features[j,256+lane(u+"/"+v)]=1
    return tuple(map(torch.from_numpy,(x,r,features)))


class Valve(nn.Module):
    def __init__(self,gru=False):
        super().__init__()
        self.gru=gru
        if gru:
            self.transition=nn.GRUCell(512,3)
            self.mix=nn.Linear(3,1)
        else:
            self.mix=nn.Sequential(nn.Linear(512,9),nn.Tanh(),nn.Linear(9,1))

    def forward(self,features,state):
        if self.gru:
            state=self.transition(features,state)
            features=state
        return self.mix(features).flatten().sigmoid(),state


def initial(reader,n,gru):
    field=reader.initial(n)
    return field,field.new_zeros(n,3 if gru else 0)


def combine(prior,x,g):
    w=g[:,None,None]
    hold=(1-w)*prior
    commit=hold+w*x
    view=(hold+x).clamp_max(16.)
    seen=torch.maximum(hold[:,:1],x[:,:1])
    return (commit,torch.cat([seen,view[:,1:]],1))


def touch(reader,gate,state,signal):
    x,r,features=signal
    old,z=state
    now=reader.hear(x)
    g,z=gate(features,z)
    active,view=combine(old,now,g)
    return (active,z),reader.select(view,r),g


def activity(reader,gate,x,features,state,forced=None):
    # The drive is read only on an examiner's scoring tick. Omitting an
    # unused read never changes the next state. forced is control only.
    old,z=state
    g,z=gate(features,z)
    if forced is not None:g=forced
    w=g[:,None,None]
    return ((1-w)*old+w*reader.hear(x),z),g


def query(reader,gate,state,questions):
    # Clone the entire causal state for each possible next question.
    x,r,f=questions
    n=len(state[0])
    branches=len(x)//n
    assert n*branches==len(x)
    fork=tuple(t.repeat_interleave(branches,0)for t in state)
    _,v,g=touch(reader,gate,fork,(x,r,f))
    return v,g.view(n,branches)


class Signals:
    """Factor identical *individual* posts to accelerate offline exercise.

    The learner sees only their light contacts in time order. The cache is
    unnecessary for deployment. It provides no history content to the gate.
    """
    def __init__(self,data,words):
        self.text=sorted({s for a in data for s in a["messages"]+a["questions"]})
        self.idx={s:j for j,s in enumerate(self.text)}
        self.table={k:j for j,k in enumerate(words)}
        self.x,self.r,self.ordered=encode(self.text,self.table)
        self.unordered=encode(self.text,self.table,False)[-1]

    def pull(self,posts,bag=False):
        take=torch.tensor([self.idx[s]for s in posts])
        f=self.unordered if bag else self.ordered
        return self.x[take],self.r[take],f[take]
