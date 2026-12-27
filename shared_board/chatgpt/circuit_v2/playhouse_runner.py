"""PLAYHOUSE. One state for owner pixels, the author's signals and simulated typing."""
from reed_cell import Actor as Serial,Console as Parent,RCHand,Speech,Live
import bookcloth_say as voice
import bookcloth_cell as cell
from bookcloth_cell import torch


class Console(Parent):
    say=voice.Talk.say


class Actor(Serial):
    def hear(self,w,text):
        old=w.speech
        net=self.author.net
        prefix=([0]if old is None else [])+[1,*self.author.lex.ids(text),3]
        self.clock.current.zero_()
        features=self.author.surface.lines([text])
        raw,body=self.clock.advance([prefix],None if old is None else old.body)
        bank=net.floor.initial(1)if old is None else old.bank
        prior=cell.empty(bank)if old is None else old.subject
        new,(signal,mode),_,kept,prime,_,_=cell.contact(net.floor,net.threader,bank,features,prior)
        assert kept.isfinite().all()and kept[:,:64].norm(dim=-1).max()<=1.0001 and kept[:,64:].abs().max()<=1.0001
        assert torch.isfinite(mode).all()and new.abs().max()<=1.
        drive=net.inlet(signal,features,self.author.arm)
        width=15 if "treadle"in net else 0
        a=self.advance(Speech(body,new,signal,mode,drive,raw,self.clock.v,body.new_zeros(1,width),kept,3),2)
        pen=self.hand.initial()._replace(memory=w.pen.memory,phase=1)
        return self.preview(Live(w.impression,a,pen,-1,0,0,0,0,0,0),prime)
