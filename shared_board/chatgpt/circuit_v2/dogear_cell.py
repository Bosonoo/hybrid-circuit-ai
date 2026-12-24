"""DOGEAR. A second compressed check, a learned inspection decision and a visible page button.

Only pixels of the owner surface and page, timing and the carried state enter
tick. There is no simulator, teaching signal or transcript accessible here.
"""
from pathlib import Path
from typing import NamedTuple
import sys
import numpy as np
import torch
from torch import nn
sys.path.insert(0,str(Path(__file__).resolve().parent))
import homeport_cell as prev
from homeport_cell import c,older,author,choice,b

KINDS=("rc","gru")
TURN=5


class Inspect(nn.Module):
    def __init__(self,kind):
        super().__init__()
        assert kind in KINDS
        self.width=12 if kind=="rc" else 9
        self.kind=kind
        self.input=nn.Linear(20,24) if kind=="rc" else nn.GRUCell(8,9)
        self.route=nn.Linear(self.width,2)
        self.n=sum(p.numel() for p in self.parameters())

    def forward(self,h,x):
        if self.kind=="rc":
            g,v=self.input(torch.cat([h,x],1)).chunk(2,1)
            h=h+g.sigmoid()*(v.tanh()-h)
        else:
            h=self.input(x,h)
        return h,self.route(h)


def make(i,kind):
    assert i in (1,2,3)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(740531+i)
        return Inspect(kind)


class State(NamedTuple):
    person:author.State
    search:c.Track
    prior:np.ndarray  # 33 real values, one older prefix check
    live:np.ndarray
    stamp:int         # -1 idle, otherwise last observed page colour
    desire:float      # learned preference, no teacher at test
    checked:int       # diagnostics, never read by the actor
    agreed:int
    took:int


def start(net,previous):
    return State(previous.person,previous.search,np.zeros(33,"f4"),
                 np.zeros(net.dog.width,"f4"),-1,0.,0,0,0)


def consider(net,state,w,centres):
    d=w.speech.detected[0]
    offered,seen,_,_,_,broad,equal,_,accepted,_=d[older.ORIGINAL+4:older.SPLIT].tolist()
    x=d.new_tensor([[offered,seen,broad,equal,accepted,float(d[-1]),float(state.prior[-1]),
                     int(centres[1] is not None)]])
    h,out=net.dog(torch.from_numpy(state.live[None]),x)
    return state._replace(live=h[0].numpy().copy(),desire=float(out.softmax(-1)[0,1]))


def second(net,state,w,pane):
    observed=older.observe(net.sensor.old,pane,w.impression) or ""
    ample=len(older.lens.section(observed)[0])>=2
    sig=older.trace(observed)
    prior=torch.from_numpy(state.prior)
    if net.dog_control=="latest":
        prior=w.speech.detected[0,older.SPLIT:]
    same=bool((sig-prior).abs().max()<=1.e-6)
    read=older.lens.look(net.readout.position,net.sensor.tokenizer,observed)
    take=bool(same and ample and float(read.mass.max())>0)
    if take:
        d=w.speech.detected.clone()
        d[:,0]=0.
        pending=w.speech.pending.clone()
        area=pending[0,-older.MORE:].view(-1)
        area[:older.MASS]=read.tokens.flatten()
        area[older.MASS:older.STOP]=read.mass
        w=w._replace(speech=w.speech._replace(detected=d,pending=pending))
    return state._replace(checked=1,agreed=int(same),took=int(take),stamp=-1),w


@torch.no_grad()
def tick(net,rgb,state,pane,age=0):
    s,t=state.person,state.search
    core=s.core
    w=core.working
    if age or rgb.shape!=(450,800,3) or rgb.dtype!=np.uint8:
        a,v,_=author.tick(net,rgb,s,age or 1)
        return a,state._replace(person=v,stamp=-1),None,None
    item=report=None
    entering=older.marker(rgb) and not core.previous and older.colour(rgb)==0
    if entering:
        state=state._replace(stamp=-1,desire=0.,checked=0,agreed=0,took=0)
        item=older.receive(net,rgb,w.impression,False)
        if item is None:
            a,s,_=author.tick(net,rgb,s,pane=pane)
            return a,state._replace(person=s),None,None
        x,y=choice.voltage(net.choice,item.lag[131:643],net.contacts.end(s.words))
        s=s._replace(mode=int(x.argmax()),decision=x,current=y,sheet=0,pen=author.rest())
        pen=net.hand.initial()._replace(memory=w.pen.memory,phase=1)
        speech=prev.welcome(net,w,item,pane)
        w=older.Live(w.impression,speech,pen,-1,0,0,0,0,0,0)
        if s.mode==1:
            state=consider(net,state,w,c.centres(rgb))
            if state.desire>.5 and net.dog_control!="off":
                s=s._replace(mode=TURN)
                state=state._replace(stamp=c.revision(rgb))
            else:w=net.preview(w)
        core=core._replace(previous=1,arrivals=core.arrivals+1,understood=core.understood+1,working=w)
        s=s._replace(core=core)
    if s.mode==TURN:
        display=c.revision(rgb)
        body=older.locate(rgb)
        if display<0 or state.stamp<0 or body is None or older.colour(rgb)!=0 or not older.marker(rgb):
            a,w=older.quiet(w,81)
            core=core._replace(working=w,elapsed=core.elapsed+1)
            return a,state._replace(person=s._replace(core=core,mode=0),stamp=-1),item,None
        if display==state.stamp:
            target=c.centres(rgb)[1]
            if target is None or w.issue:a,w=older.quiet(w,82)
            else:a,w=net.drive(w,target,*body)
            core=core._replace(working=w,elapsed=core.elapsed+1)
            return a,state._replace(person=s._replace(core=core)),item,None
        state,w=second(net,state,w,pane)
        w=net.preview(w)
        core=core._replace(working=w)
        s=s._replace(core=core,mode=1)
    if (entering and s.mode==2) or s.mode in c.LOOK:
        display=c.revision(rgb)
        body=older.locate(rgb)
        centres=c.centres(rgb)
        if display<0 or body is None or older.colour(rgb)!=0:
            a,w=older.quiet(w,73)
            core=core._replace(working=w,elapsed=core.elapsed+1)
            return a,state._replace(person=s._replace(core=core,mode=0),search=t),item,None
        if entering or display!=t.stamp:s,t,report=prev.look(net,s,t,pane,centres,display)
        if s.mode in c.LOOK:
            aim=centres[s.mode-3]
            if aim is None or w.issue:a,w=older.quiet(w,74)
            else:a,w=net.drive(w,aim,*body)
            core=core._replace(working=w,elapsed=core.elapsed+1)
            return a,state._replace(person=s._replace(core=core),search=t),item,report
    before=s.core.working
    a,s,notice=author.tick(net,rgb,s,age,pane=pane)
    now=s.core.working
    if s.mode==1 and before.pen.index==0 and now.pen.index==1:
        # Same confirmation edge as PAGETURNR. No view of sent text or role.
        state=state._replace(prior=before.speech.detected[0,older.SPLIT:].numpy().copy())
    return a,state._replace(person=s,search=t),item if item is not None else notice,report
