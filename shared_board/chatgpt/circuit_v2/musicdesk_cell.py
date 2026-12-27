"""MUSICDESK. Additional within-word state during actual simulated key events."""
from typing import NamedTuple
import torch
import loomdesk_cell as base
from loomdesk_cell import Writer,RCHand,Live,Pair,Continuous,flow
import treadle_cell as step
import treadle_say
import mixing_studio as studio


class Console(studio.Console):
    """Independent serial evaluation after the original picture-only visit."""
    say=treadle_say.Talk.say


class Speech(NamedTuple):
    body:torch.Tensor
    bank:torch.Tensor
    signal:torch.Tensor
    mode:torch.Tensor
    drive:torch.Tensor
    raw:torch.Tensor
    v:torch.Tensor
    trace:torch.Tensor
    previous:int


class Actor(base.Actor):
    def preview(self,w):
        if w.proposals>=128:return w._replace(issue=20,code=-1)
        a=w.speech
        prev=torch.tensor([a.previous],dtype=torch.long)
        net=self.author.net
        if "treadle"in net:
            z,_,trace=step.advance(net,a.v,a.raw,prev,a.signal,a.mode,a.trace)
            assert trace.isfinite().all()
        else:
            z,_=net.relay(a.v,a.raw,prev,a.signal,a.mode,True)
            trace=a.trace
        assert torch.isfinite(z).all()and z.shape==(1,4096)
        invalid=int(not bool(self.mask[int(z.argmax())]))
        k=int(z.masked_fill(~self.mask,-torch.inf).argmax())
        if k==3:trace=torch.zeros_like(trace)
        w=w._replace(speech=a._replace(trace=trace),proposals=w.proposals+1,code=k,offset=0,invalid=w.invalid+invalid)
        if k==3:return self.take(w)._replace(finished=int(w.pen.index==0))
        if k<8 or self.port.output[k]is None:return w._replace(issue=21)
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
        width=15 if "treadle"in net else 0
        a=self.advance(Speech(body,new,signal,mode,drive,raw,self.clock.v,body.new_zeros(1,width),3),2)
        pen=self.hand.initial()._replace(memory=w.pen.memory,phase=1)
        return self.preview(Live(w.impression,a,pen,-1,0,0,0,0,0,0))
