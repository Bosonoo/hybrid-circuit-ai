"""SOURCEVIEW. Estimate desired evidence before inspecting any document.

Only owner-post contacts and the unassisted, pre-answer writer activity
enter the first judgement. Word contacts for a page can arrive later.
"""
from pathlib import Path
from typing import NamedTuple
import sys
import math
import re
import numpy as np
import torch
from torch import nn
sys.path.insert(0,str(Path(__file__).resolve().parent))
from secondpost_cell import lane
from towline_cases import clauses
import rattan_cell as link

WORDS=48
WIDE=12
PIECES=4096
VIEW=224
LOCAL=70
FILTER=5*LOCAL
D=512+128+4
SALT=771951
ARMS=("bounded","gru")
MODES=("old","free","source","seek","risk","low","always","blank","wrong","gru")


def meaning(lines):
    f=np.zeros((len(lines),512),np.float32)
    for j,s in enumerate(lines):
        for group in clauses(s):
            for w in group:f[j,lane(w)]=1.
            for a,b in zip(group,group[1:]):f[j,256+lane(a+"/"+b)]=1.
    return torch.from_numpy(f)


def activity(s):
    # RATTAN's live evidence and evolving proposal used in its own read.
    x=s.author
    observed=x[:,link.SIZE-link.LINKS:link.SIZE]
    return torch.cat((link.reduce(x[:,-128:]),observed),1)


def summary(logits):
    q=logits.softmax(1)
    high,runner=q.topk(2,dim=1).values.unbind(1)
    h=-torch.special.xlogy(q,q).sum(1)/math.log(q.size(1))
    return torch.stack((high,high-runner,h,q[:,0]),1)


def preview(token_columns,item,s):
    recorded=torch.from_numpy(item.lag[131:131+512])[None]
    logits=s.output.float()
    active=logits.index_select(1,token_columns)
    other=logits.index_fill(1,token_columns,-torch.inf).logsumexp(1,keepdim=True)
    flags=summary(torch.cat((active,other),1))
    return torch.cat((recorded,activity(s),flags),1)


class Source(nn.Module):
    def __init__(self,a):
        super().__init__()
        assert a in ARMS
        self.gru=a=="gru"
        self.mix=nn.GRUCell(D,8)if self.gru else nn.Linear(D,24)
        self.choice=nn.Linear(8 if self.gru else 24,4)
        self.count=sum(p.numel()for p in self.parameters())
        assert self.count==(15732 if self.gru else 15580)

    def forward(self,x):
        # Independent comparison on a post, no second language memory.
        h=self.mix(x)if self.gru else self.mix(x).tanh()
        y=self.choice(h)
        return y[:,:3],y[:,3]


class Position(nn.Module):
    def __init__(self):
        super().__init__()
        self.current=nn.Sequential(nn.Linear(FILTER,16),nn.Tanh(),nn.Linear(16,1,bias=False))
        self.count=sum(p.numel()for p in self.parameters())
        assert self.count==5632

    def forward(self,features):
        present=features[:,:,2*LOCAL+64].bool()
        return self.current(features).squeeze(2).masked_fill(~present,-1.e4)


def section(text):
    # Shape and immediate neighbourhood only. There is no name dictionary.
    seen=re.findall("[A-Za-z]+",text[:VIEW])[:WORDS]
    table=np.zeros((WORDS+4,LOCAL),np.float32)
    for i,s in enumerate(seen):
        z=table[i+2]
        z[lane(s.lower())%64]=1
        z[64:]=(1,s[0].isupper(),s.isupper(),min(1.,len(s)/12.),1./(1+i),i/WORDS)
    return seen,np.concatenate([table[j:j+WORDS]for j in range(5)],axis=1)


def make(i,arm):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(SALT+i)
        return Position()if arm=="inspect"else Source(arm)


class Focus(NamedTuple):
    tokens:torch.Tensor
    mass:torch.Tensor


def look(reader,alphabet,text):
    heard,rows=section(text)
    # Piece spelling is bound only to a word actually visible in the view.
    candidates=torch.full((WORDS,WIDE),-1,dtype=torch.long)
    for i,x in enumerate(heard):
        letters=[j+8 for j in alphabet.encode(x).ids]+[3]
        if len(letters)<=WIDE:candidates[i,:len(letters)]=torch.tensor(letters)
    p=reader(torch.from_numpy(rows[None]))[0]
    valid=candidates[:,0].ge(8)
    p=p.masked_fill(~valid,-1.e4).softmax(0)*valid.float()
    return Focus(candidates,p)


def spelling(focus,k,raw):
    if focus is None or k>=WIDE:return raw
    seq=focus.tokens[:,k]
    use=focus.mass*seq.ge(0)
    return raw.index_add(1,seq.clamp_min(0),20.*use[None])


def confirmed(focus,k,chosen):
    if focus is None or k>=WIDE:return None
    return Focus(focus.tokens,focus.mass*focus.tokens[:,k].eq(chosen))


def decide(route,estimate,confidence,mode):
    assert mode in MODES
    if mode=="old":return 1
    if mode=="free":return 0
    if mode=="always":return 2
    if route!=2:return route
    if mode=="source":return 0
    if mode=="low":return 2*int(confidence<.8)
    if mode in ("risk","gru"):return 2*int(estimate>=.2)
    return 2
