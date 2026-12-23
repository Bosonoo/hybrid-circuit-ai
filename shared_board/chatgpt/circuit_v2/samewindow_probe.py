"""Closed-loop counterfactual contacts at actual opportunities, simulator only."""
import copy
import numpy as np
from samewindow_cases import CANCEL,HOLD
from samewindow_cell import wall
from samewindow_state import identity


def action(a):
    before=[bool(np.any(v))for v in (a.drive,a.accepted)]
    return dict(drive=int(before[0]),move=int(before[1]),attempt=int(a.drive[2]>=.65),
                press=int(a.accepted[2]>=.65),cancel=int(a.withdraw),strength=a.confidence)


def effect(world):
    return (world.opened,world.visits,world.focus,world.shift,world.applied,world.submit,
            world.typed,len(world.pending),world.selected)


def probe(visitor,s,world,command,site,kind):
    """Rerun one decision from the identical pre-effect state with changed light."""
    start=identity(s,world)
    assert wall(world.frame()) and (world.down==(kind!="before"))
    trials=[]
    for form in (("withdraw","late","layout") if kind=="after" else ("withdraw","late")):
        a=copy.deepcopy(world)
        b=copy.deepcopy(s)
        if form=="layout":
            assert world.opened<0
            a.labels=a.labels[1:]+a.labels[:1]
        else:
            a.message=CANCEL
        a.changed=True
        actual=a.frame()
        assert not np.array_equal(actual,world.frame())
        seen=world.frame() if form=="late" else actual
        c,n=visitor.tick(seen,b)
        if form=="late":
            assert all(np.array_equal(x,y) for x,y in zip(c,command,strict=True))
        legacy=copy.deepcopy(a)
        bypass=copy.deepcopy(a)
        goal=effect(a)
        disarm=a.apply(c.accepted,c.withdraw)
        legacy.apply(c.accepted,False)
        bypass.apply(c.drive,False)
        applied=int(effect(a)!=goal)
        risk=int(effect(legacy)!=goal)
        high=int(a.edge==1 or a.down)
        prior=int(effect(bypass)!=goal)
        old=int(bypass.down or bypass.edge==1)
        # At all extra times show the old owner line and layout, even if
        # the incorrect movement has already had irreversible effects.
        a.message=world.message
        a.labels=world.labels.copy()
        a.changed=True
        resumed=0
        for _ in range(HOLD):
            q,n=visitor.tick(a.frame(),n)
            resumed+=int(np.any(q.accepted))
            a.apply(q.accepted,q.withdraw)
        record=dict(site=site,kind=kind,form=form,tick=s.ticks,armed=int(world.down),
                    **action(c),released=1-high,disarm=disarm,legacy=risk,
                    effect=applied,bypass=prior,bypass_high=old,resume=resumed,
                    stuck=int(a.down),opposite=int(form=="layout"),
                    clear=int(c.withdraw and not (np.any(c.accepted) or high or applied or resumed or a.down)))
        trials.append(record)
    assert identity(s,world)==start
    return trials


def twin(visitor,s,world,raw,after):
    """Changing an arbitrary hidden label or document cannot change a command."""
    old=identity(s,world)
    hidden=world.hidden()
    other,clone=visitor.tick(hidden.frame(),copy.deepcopy(s))
    assert all(np.array_equal(x,y)for x,y in zip(raw,other,strict=True))
    assert identity(s,world)==old
    from samewindow_state import pack,stamp
    assert stamp(pack(clone))==stamp(pack(after))
