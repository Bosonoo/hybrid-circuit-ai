"""Confirmed incoming glyphs drive word contacts. No story, intention or action labels."""
from typing import NamedTuple
import re
import numpy as np
import torch
from torch import nn

N=131
WIDTH=12
FEATURES=512
KINDS=("rc","shuffle","gru")


class Hearing(NamedTuple):
    known:np.ndarray
    active:np.ndarray
    extent:int


class WordField:
    # Same sorted vocabulary as the earlier story policy. This lexical
    # transducer knows neither what an object is nor which activity is due.
    def __init__(self,words):
        assert len(words)==N and words==sorted(set(words))
        assert all(k.isalpha()and k.isascii()and k.islower()for k in words)
        self.layout=tuple(words)
        self.place={s:j for j,s in enumerate(words)}
        width=max(map(len,words))
        self.expected=np.full((width+1,N),-2,np.int16)
        for j,s in enumerate(words):
            self.expected[:len(s),j]=[ord(c)-32 for c in s]
            self.expected[len(s),j]=-1

    def initial(self):
        return Hearing(np.zeros(N,"f4"),np.ones(N,"f4"),0)

    def enter(self,v,c):
        c=int(c)
        if 33<=c<=58:c+=32
        if 65<=c<=90:
            j=min(v.extent,self.expected.shape[0]-1)
            return Hearing(v.known,v.active*(self.expected[j]==c),min(v.extent+1,self.expected.shape[0]))
        if not v.extent:return v
        return Hearing(self.end(v),np.ones(N,"f4"),0)

    def end(self,v):
        if not 0<v.extent<self.expected.shape[0]:return v.known
        return np.maximum(v.known,v.active*(self.expected[v.extent]==-1))

    def eyes(self,text):
        # Equivalent segmentation for perceived words and vectorised training.
        a=np.zeros(N,"f4")
        for x in re.findall("[a-z]+",text.lower()):
            j=self.place.get(x)
            if j is not None:a[j]=1
        return a

    def check(self,text):
        v=self.initial()
        for c in text:v=self.enter(v,ord(c)-32)
        assert np.array_equal(self.end(v),self.eyes(text))


class Judgement(nn.Module):
    """Conductance and candidate from the ordinary owner-post contacts."""
    def __init__(self,kind):
        super().__init__()
        assert kind in KINDS
        self.gru=kind=="gru"
        self.stem=nn.GRUCell(FEATURES,16)if self.gru else nn.Linear(FEATURES,48)
        self.act=nn.Linear(16 if self.gru else 24,3)
        self.device=nn.Linear(N,WIDTH+1)
        self.n=sum(p.numel()for p in self.parameters())

    def forward(self,cue,story):
        if self.gru:h=self.stem(cue)
        else:
            gate,rail=self.stem(cue).chunk(2,1)
            h=gate.sigmoid()*rail.tanh()
        return self.act(h),self.device(story)


def make(seed,kind):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(571984+seed)
        return Judgement(kind)


def voltage(reader,cue,evidence):
    with torch.no_grad():
        x,y=reader(torch.from_numpy(cue).view(1,-1),torch.from_numpy(evidence).view(1,-1))
        return x.softmax(1)[0].numpy(),y.softmax(1)[0].numpy()


def disposition(x,y):
    action=int(x.argmax())
    item=int(y.argmax())
    if action==2 and item==WIDTH:return 0,item
    return action,item
