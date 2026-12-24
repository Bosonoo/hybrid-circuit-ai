"""HOMEPORT. One visual transition. Held roles live in the same writer as output.

The ordinary post is looked at once. Only echos of actually delivered pieces
advance the slow writer during motor execution. No world or score imports.
"""
from pathlib import Path
import sys
import torch
from torch import nn
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import braid_cell as b
import scrollback_actor as previous
from scrollback_actor import (State,start,look,c,author,older,choice)
from linotype_cell import One,ink
from broadsheet_cell import charge

ARMS=("off","normal","raw","once","gru")
EXTRA=b.RANK+1


class Joined(nn.Module):
    def __init__(self,writer,roles,style):
        super().__init__()
        assert style in ARMS
        assert torch.equal(writer.interaction.cols,roles.cols)
        self.writer=writer
        self.roles=roles
        self.style=style

    @property
    def interaction(self):
        return self.writer.interaction

    def initial(self,n):
        base=self.writer.initial(n)
        return ((base[0][0].new_zeros(n,EXTRA),),)+base

    def forward(self,token,state):
        raw,tail=self.writer.stage(token,state[1:])
        value=self.writer.read(raw,token,tail)
        sense=self.interaction.feature(raw,token[:,0].eq(2))
        delta=self.roles.speak(sense,state[0][0][:,:b.RANK])
        if self.style=="off":delta=torch.zeros_like(delta)
        merged=value+torch.zeros_like(value).index_copy_(-1,self.roles.cols,delta)
        return merged[:,None],(state[0],)+tail


def attach(net,roles,compass,style):
    net.compass=compass.requires_grad_(False).eval()
    joint=Joined(net.clock.net,roles,style).requires_grad_(False).eval()
    net.clock=One(joint)
    return net


def sense(layer,net,prior,detected,item):
    x=torch.from_numpy(item.contacts[None])
    lag=torch.from_numpy(item.lag[None])
    age,features,_=lag.split((b.V,512,3),1)
    # One permission, one field, one update for a post. Original spelling
    # read is unchanged. Normalisation affects the returned role evidence only.
    now=layer.net.hear(x)
    old=torch.zeros_like(now) if detected is None else detected[:,3:older.ORIGINAL].view_as(now)
    g,_=layer.permission(features,None)
    field,view=b.post.combine(old,now,g)
    vote=layer.net.select(view,age)
    preference=layer.pref(torch.cat((now[:,0],age),1))
    retained=torch.cat((preference,torch.full_like(preference,2.),g[:,None],field.flatten(1)),1)
    planned=prior[:,:b.RANK]
    mass=prior[:,b.RANK]
    if net.style!="raw":
        adjusted=(old/mass.clamp_min(1.e-6)[:,None,None]).clamp(-16.,16.)
        _,view=b.post.combine(adjusted,now,g)
    signal=b.channels(layer.net,b.propagate(layer.net,view))
    reading,_=net.roles.read(signal)
    plan=net.roles.next(reading,planned)
    pulse=torch.cat((plan,(mass*(1-g)+g)[:,None]),1)
    return pulse,retained,vote.softmax(1)


def welcome(net,w,item,pane):
    clock=net.clock
    old=w.speech
    seen=item.pieces
    assert seen[0]==0 and seen[-2:]==[3,2]
    if old is None:_,history=clock.advance([seen[:-1]])
    else:_,history=charge(clock,old.author,seen[1:-1])
    pulse,retained,vote=sense(net.readout,clock.net,history,None if old is None else old.detected,item)
    history=torch.cat((pulse,history[:,EXTRA:]),1)
    raw,history=charge(clock,history,[seen[-1]])
    active=torch.ones(1,dtype=torch.bool)
    # The old visual selector indexes the original leading author block.
    # Present a view of that block, then retain the whole extended state.
    inc=ink.Activity(history[:,EXTRA:],raw,retained,vote,active.clone(),active,net.readout.initial(1))
    response=older.collect(net,pane,w.impression,inc,item,old)
    return response._replace(author=history)


# SCROLLBACK optics, press mechanics and evidence transitions. Only the
# post intake changes. The older visitor does not see any second writer.
@torch.no_grad()
def tick(net,rgb,state,pane,age=0):
    s,t=state
    core=s.core
    w=core.working
    if age or rgb.shape!=(450,800,3)or rgb.dtype!=np.uint8:
        a,v,_=author.tick(net,rgb,s,age or 1)
        return a,State(v,t),None,None
    item=report=None
    entering=older.marker(rgb)and not core.previous and older.colour(rgb)==0
    if entering:
        item=older.receive(net,rgb,w.impression,False)
        if item is None:
            a,s,_=author.tick(net,rgb,s,pane=pane)
            return a,State(s,t),None,None
        x,y=choice.voltage(net.choice,item.lag[131:643],net.contacts.end(s.words))
        s=s._replace(mode=int(x.argmax()),decision=x,current=y,sheet=0,pen=author.rest())
        pen=net.hand.initial()._replace(memory=w.pen.memory,phase=1)
        speech=welcome(net,w,item,pane)
        w=older.Live(w.impression,speech,pen,-1,0,0,0,0,0,0)
        if s.mode==1:w=net.preview(w)
        core=core._replace(previous=1,arrivals=core.arrivals+1,understood=core.understood+1,working=w)
        s=s._replace(core=core)
    if (entering and s.mode==2)or s.mode in c.LOOK:
        display=c.revision(rgb)
        body=older.locate(rgb)
        centres=c.centres(rgb)
        if display<0 or body is None or older.colour(rgb)!=0:
            a,w=older.quiet(w,73)
            core=core._replace(working=w,elapsed=core.elapsed+1)
            return a,State(s._replace(core=core,mode=0),t),item,None
        if entering or display!=t.stamp:s,t,report=look(net,s,t,pane,centres,display)
        if s.mode in c.LOOK:
            aim=centres[s.mode-3]
            if aim is None or w.issue:a,w=older.quiet(w,74)
            else:a,w=net.drive(w,aim,*body)
            core=core._replace(working=w,elapsed=core.elapsed+1)
            return a,State(s._replace(core=core),t),item,report
    a,s,notice=author.tick(net,rgb,s,pane=pane)
    return a,State(s,t),item if item is not None else notice,report
