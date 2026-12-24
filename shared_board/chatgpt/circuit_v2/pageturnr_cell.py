"""PAGETURNR. Inspect a page without losing other existing replies."""
from pathlib import Path
import sys
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from pageturn_cell import (Fingers,locate,withdraw,marker,quiet,colour,receive,IDLE,during_contact,
                            begin,Live,initial,ORIGINAL,MORE,MASS,STOP,lens,observe,LABELS as OLD)
import pageturn_cell as parent

ARMS=("seal","open")
LABELS=OLD+("range_ok","trace_ok","delta","accept","filled")
WIDTH=32
HOLD=WIDTH+1
SPLIT=ORIGINAL+len(LABELS)


def add(z,j,code):
    # Half-bin offset means even a space contributes. 224 glyphs contribute
    # to 32 phases. Different glyphs can collide after a multi-letter edit.
    assert 0<=code<=94 and 0<=j<lens.VIEW
    s=1 if (j//WIDTH)%2==0 else -1
    z[j%WIDTH]+=s*(2*code-93)/1024.
    z[-1]=(j+1)/256.


def trace(text):
    z=torch.zeros(HOLD)
    for j,c in enumerate(text[:lens.VIEW]):add(z,j,ord(c)-32)
    return z


def echoed(before,after):
    # Newly confirmed means the keyboard changed, it matched the expectation
    # and the policy advanced. The observer never gets a delivered string.
    p,q=before.pen,after.pen
    if q.index==p.index:return after
    assert q.index==p.index+1 and after.speech is not None
    if q.index>lens.VIEW:return after
    detected=after.speech.detected.clone()
    part=detected[0,SPLIT:]
    assert len(part)==HOLD
    if q.index==1:part.zero_()
    assert p.index==int(256*part[-1])
    add(part,p.index,int(q.expected[-1]))
    return after._replace(speech=after.speech._replace(detected=detected))


def collect(policy,pane,pair,speech,item,previous):
    layer=policy.readout
    x=lens.preview(policy.clock.net.interaction.cols,item,speech)
    score,risk=layer.selector(x)
    intent=int(score.argmax(1))
    doubt=float(risk.sigmoid())
    mode=lens.decide(intent,doubt,0.,"risk")
    route=speech.detected
    assert route.shape==(1,ORIGINAL)
    start=float(route[0,0])
    design=route.clone()
    tail=route.new_zeros(1,HOLD)if previous is None else previous.detected[:,SPLIT:]
    assert tail.shape==(1,HOLD)
    tracks=speech.pending.clone()
    peak=length=seen=broad=equal=accept=0
    where=-1
    delta=-1.
    offered=int(mode==2)
    if offered:
        assert pane is not None and pane.shape==(450,800,3)and pane.dtype==np.uint8
        observed=observe(policy.sensor.old,pane,pair)or ""
        length=len(observed)
        seen=int(length>0)
        broad=int(len(lens.section(observed)[0])>=2)
        delta=float((trace(observed)-tail[0]).abs().max())
        equal=int(delta<=1e-6)
        reading=lens.look(layer.position,policy.sensor.tokenizer,observed)
        peak=float(reading.mass.max())
        if peak:where=int(reading.mass.argmax())
        accept=int(peak>0 and (layer.mode=="open"or (broad and equal)))
        if accept:
            design[:,0]=0.
            packed=tracks[0,-MORE:].view(-1)
            packed[:MASS]=reading.tokens.flatten()
            packed[MASS:STOP]=reading.mass
    stats=design.new_tensor([[start,intent,doubt,mode,offered,seen,peak,length,where,broad,equal,
                              delta,accept,int(256*tail[0,-1])]])
    assert stats.shape[1]==len(LABELS)
    return speech._replace(pending=tracks,detected=torch.cat((design,stats,tail),1))


def on_post(policy,w,item,pane):
    pen=policy.hand.initial()._replace(memory=w.pen.memory,phase=1)
    entered=begin(policy,w.speech,item)
    speech=collect(policy,pane,w.impression,entered,item,w.speech)
    return policy.preview(Live(w.impression,speech,pen,-1,0,0,0,0,0,0))


@torch.no_grad()
def act(policy,rgb,s,age=0,pane=None):
    w=s.working
    s=s._replace(elapsed=s.elapsed+1)
    if age or rgb.shape!=(450,800,3)or rgb.dtype!=np.uint8:
        a,w=quiet(w,41)
        return a,s._replace(working=w),None
    current=int(marker(rgb))
    edge=current and not s.previous
    s=s._replace(previous=current)
    item=None
    live=colour(rgb)
    if edge:
        during=live==1
        item=receive(policy,rgb,w.impression,during)
        s=s._replace(arrivals=s.arrivals+1,understood=s.understood+int(item is not None),
                     cuts=s.cuts+int(during))
        if item is None or live<0 or (during and w.speech is None):
            a,w=quiet(w,42)
            return a,s._replace(working=w),item
        if during:
            w,declined=during_contact(policy,w,item)
            s=s._replace(declines=s.declines+declined)
        else:w=on_post(policy,w,item,pane)
    if live<0:
        # The marker and the focus rim disappeared. Hold every committed
        # language value and the learned hand memory until a real post.
        a,w=quiet(w,w.issue)
    elif w.speech is None:
        a,w=IDLE,w
    else:
        before=w
        a,w=policy.tick(rgb,w,age)
        w=echoed(before,w)
    return a,s._replace(working=w),item


def tick(policy,rgb,s,age=0,pane=None):
    command,after,item=act(policy,rgb,s,age,pane)
    if not age and isinstance(policy.hand,Fingers)and after.declines>s.declines:
        button=locate(rgb)
        pen=s.working.pen
        if button is not None and button[1]and pen.phase>=2 and 0<=pen.next_key<95:
            assert item is not None and not command.any()
            # Same switching threshold as the earlier contact test, from
            # the model's observed permission. No held physical button.
            command=withdraw(policy.hand.pair,np.float32(button[1]),float(item.lag[-3]>.5))
    return command,after,item




def describe(policy,pair):
    info=parent.describe(policy,pair)
    info["added_state"]+=HOLD+len(LABELS)-len(OLD)
    return info


def load(file,seal,condition):
    assert condition in ARMS
    live,pair,i,_=parent.load(file,seal,"scan")
    live.readout.mode=condition
    return live,pair,i,condition
