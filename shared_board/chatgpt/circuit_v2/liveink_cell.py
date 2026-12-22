"""LIVEINK. One bounded sensory pulse from accepted writer replies, inside the live record."""
from pathlib import Path
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import paperkey_cell as parent
from paperkey_cell import local
from flydesk_cell import visible

SLOTS=64
# Fill, count of ended words, in-word current and 64 short-lived glyph levels.
SPAN=SLOTS+3
CANDIDATE=3


def begin():
    return torch.zeros(SPAN,dtype=torch.float64)


def advance(sig,text,limit=CANDIDATE,stop=False):
    """Punctuation or whitespace closes a word, a piece boundary does not."""
    assert limit in (1,CANDIDATE,16) and sig.shape==(SPAN,)
    v=sig.numpy().copy()
    if v[0]<0:
        return sig,None
    n,count,wet=map(int,v[:3])
    assert n<SLOTS and 0<=count<limit and wet in (0,1)
    for char in text:
        number=32 if char=="\n" else ord(char)
        assert 32<=number<=126
        v[3+n]=number-32
        n+=1
        letter=int(65<=number<=90 or 97<=number<=122)
        count+=wet*(1-letter)
        wet=letter
        if count==limit or n==SLOTS:
            break
    if count==limit or n==SLOTS or stop:
        raw=v[3:3+n].astype(np.int16)
        r=begin()
        r[0]=-1.
        return r,raw
    v[:3]=(n,count,wet)
    return torch.from_numpy(v),None


def owner(desk,x,previous):
    return desk.slow.tick(*parent.optics(desk.net.writer.pins,desk.word.alphabet,x),local.OWNER,previous)


def self_echo(desk,state,signal,text,limit=CANDIDATE,stop=False):
    signal,raw=advance(signal,text,limit,stop)
    if raw is not None:
        x,y=parent.optics(desk.net.writer.pins,desk.word.alphabet,raw)
        state,_,_=desk.slow.tick(x,y,local.SELF,state)
    return state,signal


class SelfEcho(parent.Echo):
    """Author output only after electrical confirmation of each applied piece."""
    def __init__(self,desk):
        super().__init__(desk.net.writer)
        self.slow=desk.slow
        self.alphabet=desk.word.alphabet
        self.dim=parent.EARLIER+self.slow.width+local.ROWS*parent.COLS

    def __call__(self,x,s):
        k=int(x[0,0])
        scores,next_state=super().__call__(x,s)
        if k==2:
            return scores,next_state
        record=next_state[-1][0]
        # Two inherited currents mark an initial visit and a Write destination.
        if not (record[0] and record[2]):
            return scores,next_state
        if record.numel()==self.dim:
            signal=begin()
        else:
            assert record.numel()==self.dim+SPAN
            signal=record[self.dim:]
        if signal[0]<0:
            return scores,next_state
        raw=visible(self.writer.port,k) if k!=3 else ""
        signal,window=advance(signal,raw,stop=k==3)
        buf=record[:self.dim]
        if window is not None:
            head,prior=parent.unpack(buf,self.slow)
            a,b=parent.optics(self.writer.pins,self.alphabet,window)
            saved=self.slow.tick(a,b,local.SELF,prior)[0]
            buf=parent.pack(head,saved)
        new=torch.cat((buf,signal))
        return scores,next_state[:-1]+((new,),)


class LiveDesk(parent.Desk):
    def __init__(self,base):
        self.__dict__.update(vars(base))
        self.net=SelfEcho(base)

    def take(self,rgb,s):
        # When another request arrives, the completed sensory buffer is empty.
        if s.choice<0 and s.page.language:
            u=s.page.language
            r=u[-1][0]
            if r.numel()==self.net.dim+SPAN:
                assert r[self.net.dim]<0 and not r[self.net.dim+1:].any()
                s=s._replace(page=s.page._replace(language=u[:-1]+((r[:self.net.dim],),)))
        return super().take(rgb,s)
