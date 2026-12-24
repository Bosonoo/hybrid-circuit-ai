"""SHIPMATE. Replace the activity path in the one-tick DOGEAR transition.
No extra answer model, external navigation, post label or additional read.
"""
import numpy as np
import torch
from torch import nn
import mandate_cell as clause
from dogear_cell import (State,prev,c,older,author,choice,consider,second,TURN)
import dogear_cell as old


class Ordered(nn.Module):
    def __init__(self,reader):
        super().__init__()
        self.reader=reader
        self.device=nn.Linear(choice.N,choice.WIDTH+1)


def decide(net,item,perceived,words):
    evidence=net.contacts.end(words)
    if isinstance(net.choice,choice.Judgement):
        return choice.voltage(net.choice,item.lag[131:643],evidence)
    rows=clause.encode([perceived])
    assert torch.equal(rows.amax(1).float()[0],torch.from_numpy(item.lag[131:643]))
    x=net.choice.reader(rows)
    y=net.choice.device(torch.from_numpy(evidence).view(1,-1))
    assert x.isfinite().all()and y.isfinite().all()
    return x.softmax(1)[0].numpy(),y.softmax(1)[0].numpy()


def start(net,entry):
    return old.start(net,prev.start(net,entry))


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
        perceived=older.observe(net.sensor.old,rgb,w.impression)
        item=net.sensor.encode(perceived)
        if item is None:
            a,s,_=author.tick(net,rgb,s,pane=pane)
            return a,state._replace(person=s),None,None
        x,y=decide(net,item,perceived,s.words)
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
