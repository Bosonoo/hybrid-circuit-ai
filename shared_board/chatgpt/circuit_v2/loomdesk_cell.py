"""LOOMDESK. Marked pixels and prior continuous state are the whole live interface.
One 52M author, a recurrent hand and the previously calibrated glyph and echo contacts.
"""
from typing import NamedTuple
from types import SimpleNamespace
import numpy as np
import torch
from keyway_cell import Writer,colour
from foldoutr_cell import Pair,observe
from linotype_cell import Companion,Live,quiet
from broadsheet_cell import Continuous,marker,initial
import bobbin_cell as flow


class Speech(NamedTuple):
    body:torch.Tensor
    bank:torch.Tensor
    signal:torch.Tensor
    mode:torch.Tensor
    drive:torch.Tensor
    raw:torch.Tensor
    v:torch.Tensor
    previous:int


class RCHand(Writer):
    def __init__(self,parts,view):
        self.kind="rc"
        self.p={k:v.numpy()for k,v in parts.items()}
        self.w=view.numpy()
        self.clock=False
        assert self.w.shape==(129,190)


class Actor(Companion):
    """Scratch tensors in clock are reloaded on every transition from the caller."""
    def __init__(self,author,hand,port):
        self.author=author
        self.clock=author.clock
        self.hand=hand
        self.port=port
        self.mask=author.allowed
        self.sensor=SimpleNamespace(old=hand.w)

    def origin(self):
        return initial(self,Pair(np.zeros((129,95),np.float32),np.zeros(95,np.int32)))

    def advance(self,a,k):
        tick=self.clock
        tick.buf.copy_(a.body)
        tick.current.zero_()
        if k==2 or k>=8:tick.current.copy_(a.drive[:,None])
        tick.x.fill_(k)
        data=tick.one()
        tick.ticks+=1
        assert torch.isfinite(data).all()
        return a._replace(body=data[:,4096:].clone(),raw=data[:,:4096].clone(),v=tick.v.clone(),previous=k)

    def take(self,w):
        # Inherited optical inspection only calls this for a complete piece.
        return w._replace(speech=self.advance(w.speech,w.code))

    def preview(self,w):
        if w.proposals>=128:return w._replace(issue=20,code=-1)
        a=w.speech
        prev=torch.tensor([a.previous],dtype=torch.long)
        z,_=self.author.net.relay(a.v,a.raw,prev,a.signal,a.mode,True)
        assert torch.isfinite(z).all()and z.shape==(1,4096)
        invalid=int(not bool(self.mask[int(z.argmax())]))
        k=int(z.masked_fill(~self.mask,-torch.inf).argmax())
        w=w._replace(proposals=w.proposals+1,code=k,offset=0,invalid=w.invalid+invalid)
        if k==3:
            return self.take(w)._replace(finished=int(w.pen.index==0))
        if k<8 or self.port.output[k] is None:return w._replace(issue=21)
        return w

    def hear(self,w,text):
        old=w.speech
        net=self.author.net
        prefix=([0]if old is None else [])+[1,*self.author.lex.ids(text),3]
        self.clock.current.zero_()
        features=self.author.surface.lines([text])
        raw,body=self.clock.advance([prefix],None if old is None else old.body)
        bank=net.floor.initial(1)if old is None else old.bank
        new,(signal,mode),_=flow.contact(net.floor,bank,features)
        assert torch.isfinite(mode).all()and new.abs().max()<=1.
        drive=net.inlet(signal,features,self.author.arm)
        a=self.advance(Speech(body,new,signal,mode,drive,raw,self.clock.v,3),2)
        pen=self.hand.initial()._replace(memory=w.pen.memory,phase=1)
        return self.preview(Live(w.impression,a,pen,-1,0,0,0,0,0,0))

    @torch.no_grad()
    def step(self,rgb,s,age=0):
        w=s.working
        s=s._replace(elapsed=s.elapsed+1)
        if age or rgb.shape!=(450,800,3)or rgb.dtype!=np.uint8:
            a,w=quiet(w,41)
            return a,s._replace(working=w),None
        edge=marker(rgb)
        new=edge and not s.previous
        s=s._replace(previous=int(edge))
        live=colour(rgb)
        line=None
        if new:
            line=observe(self.hand.w,rgb,w.impression)if live==0 else None
            s=s._replace(arrivals=s.arrivals+1,cuts=s.cuts+int(live==1))
            if line:
                try:w=self.hear(w,line)
                except ValueError:line=None
            if not line:
                a,w=quiet(w,42)
                return a,s._replace(working=w),None
            s=s._replace(understood=s.understood+1,declines=s.declines+int(w.finished))
        if live<0 or w.speech is None:a,w=quiet(w,w.issue)
        else:a,w=super().tick(rgb,w)
        return a,s._replace(working=w),line
