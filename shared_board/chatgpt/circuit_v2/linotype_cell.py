"""LINOTYPE. One paused-at-echo transition. No scoring, UI or task definitions.

The slower language currents advance on a request or a confirmed piece.
The faster motor and echo currents advance every active simulated tick.
"""
import numpy as np
import torch
from typing import NamedTuple
import marquee_cell as ink
from foldoutr_cell import Pair,currents
from keyway_cell import Pen,colour,lattice,locate
from keywayr_cell import symbols,line
from seafold_read import Clock,pack


class One(Clock):
    """A one-lane version of the same one-tick inference code."""
    def __init__(self,net):
        self.net=net.eval()
        self.graph=None
        self.init=net.initial(1)
        self.layout=[tuple(a.shape[1]for a in b) for b in self.init]
        self.buf=pack(self.init)
        self.x=torch.zeros(1,1,dtype=torch.long)
        self.ticks=0

    def advance(self,lists):
        assert len(lists)==1 and lists[0]
        self.buf.copy_(pack(self.init))
        for k in lists[0]:
            self.x.fill_(k)
            data=self.one()
            self.buf.copy_(data[:,4096:])
        return data[:,:4096].clone(),self.buf.clone()


class Live(NamedTuple):
    impression:Pair
    speech:object
    pen:Pen
    code:int
    offset:int
    proposals:int
    invalid:int
    ticks:int
    issue:int
    finished:int


def detect(weights,pair,x):
    # Only one new template set from the public calibration exercise.
    a=currents(weights,x)
    b=x@pair.template
    b[:,pair.count==0]=-np.inf
    return np.maximum(a,b).argmax(1).astype(np.int16)


def board(weights,pair,rgb,place):
    details=symbols(None,rgb,place)
    if details is None:return None
    codes=detect(weights,pair,details[:,:129])
    codes[details[:,-2]!=0]=95
    codes[details[:,-1]!=0]=96
    return codes


def echo(weights,pair,rgb):
    pixels=line(None,rgb,143)
    if pixels is None:return None
    return detect(weights,pair,pixels)


def quiet(state,issue):
    return np.zeros(3,np.float32),state._replace(issue=issue,finished=1,pen=state.pen._replace(held=0))


class Companion:
    def __init__(self,net,readout,sensor,port,hand,legal):
        self.clock=One(net)
        self.readout=readout
        self.sensor=sensor
        self.port=port
        self.hand=hand
        self.mask=legal
        assert np.array_equal(sensor.old,hand.w)

    def birth(self,impression):
        return Live(impression,None,self.hand.initial(),-1,0,0,0,0,0,0)

    def preview(self,s):
        if s.proposals>=192:return s._replace(issue=20,code=-1)
        z,_,blocked,_=ink.propose(self.readout,s.speech,self.mask)
        k=int(z[0])
        s=s._replace(proposals=s.proposals+1,code=k,offset=0,invalid=s.invalid+int(blocked[0]))
        if k==3:
            s=self.take(s)
            return s._replace(finished=int(s.pen.index==0))
        if not 8<=k<4096 or self.port.output[k] is None:return s._replace(issue=21)
        return s

    def take(self,s):
        token,active,_,_=ink.propose(self.readout,s.speech,self.mask)
        assert int(token[0])==s.code
        speech=ink.advance(self.clock,self.readout,s.speech,token,active)
        return s._replace(speech=speech)

    def ready(self,rgb,s):
        # The field must first be opened through a real simulated press.
        places=lattice(rgb)
        if places is None:return s._replace(issue=5)
        codes=board(self.sensor.old,s.impression,rgb,places)
        if codes is None:return s._replace(issue=6)
        p=s.pen._replace(held=0,phase=2,place=places,keys=codes)
        return s._replace(pen=p)

    def drive(self,s,target,pos,down):
        command,pen=self.hand.drive(s.pen,target,pos,down)
        return command,s._replace(pen=pen)

    def letter(self,s):
        assert s.code>=8
        return int(self.port.output[s.code][s.offset])

    def inspect(self,rgb,s):
        p=s.pen
        actual=echo(self.sensor.old,s.impression,rgb)
        if actual is None:return s._replace(issue=9)
        attempt=np.append(p.expected,np.int16(self.letter(s)))[-72:]
        # A uniform rolling window cannot distinguish a dropped character
        # from a repeated confirmed one. Do not act on that ambiguity.
        if np.array_equal(attempt,p.expected):return s._replace(issue=10)
        if np.array_equal(actual,p.expected):
            if p.clock<=48:return s._replace(pen=p._replace(clock=p.clock+1))
            return s._replace(pen=p._replace(clock=0,retries=p.retries+1))
        if not np.array_equal(actual,attempt):return s._replace(issue=11)
        p=p._replace(clock=0,index=p.index+1,expected=attempt)
        s=s._replace(pen=p,offset=s.offset+1)
        if s.offset==len(self.port.output[s.code]):return self.preview(self.take(s))
        return s

    @torch.no_grad()
    def tick(self,rgb,s,age=0):
        s=s._replace(ticks=s.ticks+1)
        if s.finished or s.issue:return quiet(s,s.issue)
        if age!=0 or rgb.shape!=(450,800,3)or rgb.dtype!=np.uint8:return quiet(s,1)
        focus=colour(rgb)
        if focus<0:return quiet(s,2)
        if s.speech is None:
            if focus:return quiet(s,3)
            creation=self.sensor.see(rgb,age,s.impression)
            if creation is None:return quiet(s,4)
            live=ink.begin(self.clock,self.readout,[creation])
            s=self.preview(s._replace(speech=live,pen=s.pen._replace(phase=1)))
            if s.issue or s.finished:return quiet(s,s.issue)
        at=locate(rgb)
        if at is None:return quiet(s,7)
        pos,down=at
        if s.pen.phase==1:
            if not focus:
                a,b=np.where((rgb[127:185,:,0]==46)&(rgb[127:185,:,1]==100))
                if len(b)<200:return quiet(s,8)
                return self.drive(s,np.array([b.mean(),a.mean()+127],np.float32),pos,down)
            s=self.ready(rgb,s)
            if s.issue:return quiet(s,s.issue)
        if not focus:return quiet(s,12)
        p=s.pen
        if p.held and not down:
            if p.next_key==95:
                high=board(self.sensor.old,s.impression,rgb,p.place)
                if high is None:return quiet(s,13)
                p=p._replace(marks=high,phase=3,held=0)
            elif p.next_key==96:return quiet(s,14)
            else:p=p._replace(phase=2,held=0,clock=1)
            s=s._replace(pen=p)
        if p.clock:
            s=self.inspect(rgb,s)
            if s.issue or s.finished:return quiet(s,s.issue)
            p=s.pen
            if p.clock:return np.zeros(3,np.float32),s
        desired=96 if s.code==3 else self.letter(s)
        caps=p.keys if p.phase==2 else p.marks
        target=np.flatnonzero(caps==desired)
        if not len(target)and p.phase==2:
            desired=95
            target=np.flatnonzero(caps==desired)
        if len(target)!=1:return quiet(s,15)
        return self.drive(s._replace(pen=p._replace(next_key=desired)),p.place[target[0]],pos,down)
