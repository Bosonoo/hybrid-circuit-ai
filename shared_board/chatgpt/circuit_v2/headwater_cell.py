"""Sentence position in a fixed contact budget. No instruction dictionaries."""
from pathlib import Path
import sys
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import secondpost_cell as original
from towline_cases import clauses


def alphabet(posts):
    counts={}
    for text in posts:
        for phrase in clauses(text):
            for w in phrase:counts[w]=counts.get(w,0)+1
    return sorted(sorted(counts,key=lambda w:(-counts[w],w))[:256])


def currents(posts,alphabet):
    assert len(alphabet)<=256 and len(set(alphabet))==len(alphabet)
    word={w:k for k,w in enumerate(alphabet)}
    arr=np.zeros((len(posts),512),dtype=np.float32)
    for n,q in enumerate(posts):
        count={}
        relative={}
        for phrase in clauses(q):
            last=len(phrase)-1
            for j,w in enumerate(phrase):
                k=word.get(w)
                if k is None:continue
                relative[k]=relative.get(k,0.)+((last-2*j)/last if last else 0.)
                count[k]=count.get(k,0)+1
        for k,num in count.items():
            arr[n,k]=1.
            arr[n,256+k]=relative[k]/num
    assert np.isfinite(arr).all() and abs(arr).max()<=1.
    return torch.from_numpy(arr)


def choose(x,style):
    if style=="flat":return x[:,:256].repeat(1,2)
    if style=="flip":return torch.cat((x[:,:256],-x[:,256:]),1)
    assert style in ("slope","gru")
    return x


class View:
    """Pure cache over the observable current utterance. No past, future or event tag."""
    def __init__(self,data,words,lex):
        self.source=original.Signals(data,words)
        self.slope=currents(self.source.text,lex)
        self.use("hash")

    def use(self,kind):
        self.x=self.source.ordered if kind in ("hash","mixed","hold","examiner")else choose(self.slope,kind)

    def codes(self,text):
        return torch.tensor([self.source.idx[q]for q in text])

    def pull(self,text,bag=False):
        assert not bag
        k=self.codes(text)
        return self.source.x[k],self.source.r[k],self.x[k]


def readings(net,f):
    # Rows are an opening, a possible amendment, a side post, and three
    # mutually exclusive questions. All three start from the same state.
    z=f.new_zeros(len(f),3 if net.gru else 0)
    signals=[]
    for x in f[:,:3].unbind(1):
        y,z=net(x,z)
        signals.append(y)
    last,_=net(f[:,3:].reshape(-1,512),z.repeat_interleave(3,0))
    return torch.cat((torch.stack(signals,1),last.reshape(len(f),3)),1)
