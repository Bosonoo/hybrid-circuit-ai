"""LINEHOLD. An intervention on the existing during-contact write path.

Preserve unfinished author activity on a perceived go. Refusal and the
hand have the same live policy as KEYBRAKE. Simulation only.
"""
import numpy as np
import torch
from broadsheet_cell import (marker,receive,on_post,colour,IDLE,quiet,charge)
from unpress_cell import Fingers,locate,withdraw


def during_contact(policy,w,item):
    # The notice RC ran in sensor.encode before this decision. The only
    # change is whether the author also receives words on a continuation.
    assert item.pieces[0]==0 and item.pieces[-1]==2
    declined=int(item.lag[-3]>.5)
    if not declined:
        return w._replace(finished=0),declined
    _,state=charge(policy.clock,w.speech.author,item.pieces[1:-1])
    return w._replace(speech=w.speech._replace(author=state),finished=1),declined


@torch.no_grad()
def act(policy,rgb,s,age=0):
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
        else:w=on_post(policy,w,item)
    if live<0:
        # The marker and the focus rim disappeared. Hold every committed
        # language value and the learned hand memory until a real post.
        a,w=quiet(w,w.issue)
    elif w.speech is None:
        a,w=IDLE,w
    else:a,w=policy.tick(rgb,w,age)
    return a,s._replace(working=w),item


def tick(policy,rgb,s,age=0):
    command,after,item=act(policy,rgb,s,age)
    if not age and isinstance(policy.hand,Fingers)and after.declines>s.declines:
        button=locate(rgb)
        pen=s.working.pen
        if button is not None and button[1]and pen.phase>=2 and 0<=pen.next_key<95:
            assert item is not None and not command.any()
            # Same switching threshold as the earlier contact test, from
            # the model's observed permission. No held physical button.
            command=withdraw(policy.hand.pair,np.float32(button[1]),float(item.lag[-3]>.5))
    return command,after,item
