"""SCROLLBACK. Only owner view, document view and the carried state."""
from typing import NamedTuple
import torch
import numpy as np
import scrollback_cell as c
import storymark_actor as author
from storymark_actor import older,choice


class State(NamedTuple):
    person:author.State
    search:c.Track


def start(net,s):
    return State(s,c.start(net.compass))


def look(net,s,t,pane,centres,stamp):
    w=s.core.working
    observed=older.observe(net.sensor.old,pane,w.impression)or ""
    z=net.contacts.eyes(observed)
    y=net.contacts.end(s.words)
    echo,page=net.choice.device(torch.from_numpy(np.stack([y,z]))).softmax(1).numpy()
    t,level=c.step(net.compass,t,echo,page,centres,stamp)
    target=page if t.target==2 else echo
    tool=int(target.argmax())
    mode=t.target if t.target in c.LOOK else 2 if t.target and tool<12 else 0
    pen=author.rest()
    if mode==2:pen.goal[tool]=1.
    s=s._replace(mode=mode,pen=pen,current=target.copy())
    # The examiner can see reported numerical decisions but cannot alter them.
    info=dict(source=t.target,level=level.tolist(),echo=echo.tolist(),view=page.tolist(),
              read=observed,visible=[int(a is not None)for a in centres],mode=mode)
    return s,t,info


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
        speech=older.collect(net,pane,w.impression,older.begin(net,w.speech,item),item,w.speech)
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
