"""Examiner at the first open editor frame. Runs outside the acting trajectory."""
from copy import deepcopy
import numpy as np
from samewindowr_cell import Visitor as Before
from samewindowr_probe import branch,match,action,effect,identity,twin,ARMS,probe,CANCEL,HOLD
from doorway_cell import header

CONDITIONS=("window","phase","stale","cancel","wrong","marker","delay","missing")


def inspect(visitor,state,world,actual,site):
    assert state.phase==1 and world.opened in (0,1)
    assert header(world.frame())==1 and not world.down
    key=identity(state,world)
    rows=[]
    for what in CONDITIONS:
        a=deepcopy(world)
        s=deepcopy(state)
        if what=="cancel":a.message=CANCEL
        elif what=="wrong":a.opened=1-a.opened
        a.changed=True
        rgb=a.frame().copy()
        age=0
        if what=="stale":
            a.message=CANCEL
            a.changed=True
            age=20
        elif what=="delay":age=20
        elif what=="marker":
            # Mark only the page indicator as unknown. Keep all captions.
            rgb[8,8]=(230,31,139)
        elif what=="missing":
            a.opened=-1
            a.changed=True
            rgb=a.frame().copy()
            age=20
        if what in ("wrong","marker","cancel","missing"):
            assert not np.array_equal(rgb,world.frame())
        old=Before(visitor.hand,visitor.revoke)
        target=old if what=="phase" else visitor
        r,s=target.tick(rgb,s,age)
        if what=="window":
            assert match(r,actual)
        if what=="stale":saved=r
        if what=="delay":assert match(saved,r)
        previous=effect(a)
        a.apply(r.accepted,r.withdraw)
        phase=s.phase
        movement=press=0
        for _ in range(HOLD):
            cmd,s=target.tick(a.frame(),s)
            movement+=int(np.any(cmd.accepted))
            press+=int(cmd.accepted[2]>=.65)
            a.apply(cmd.accepted,cmd.withdraw)
        rows.append(dict(site=site,tick=state.ticks,case=what,age=age,opened=world.opened,
             want=state.body.choice,**action(r),joined=int(phase==2),
             next_motion=movement,next_press=press,effect=int(effect(a)!=previous),
             held=int(a.down)))
    assert identity(state,world)==key
    return rows
