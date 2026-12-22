"""LIVEINKR. Matched updates, causal mask, echo boundary and intervention checks."""
from pathlib import Path
import sys
import copy
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import liveinkr_learn as m
from liveink_cell import begin,advance
from seating_learn import objective
from sourcebook_learn import build,training_data


def test():
    m.old.old.configure()
    print("lock",m.lock())
    rows,keep=next(m.experience(1))
    assert keep.sum()==16 and torch.equal(keep[::2],keep[1::2])
    assert rows==next(m.experience(1))[0]
    assert rows!=next(m.experience(2))[0]
    u=training_data(rows,None)
    plain=[m.replace(r,history=r.history[2:]) for r in rows]
    for row in plain:
        s=row.history[0]
        _,raw=advance(begin(),s,stop=True)
        assert bytes(raw.astype("uint8")+32).decode("ascii")==m.opening(s)
    pairs=m.task.held("extra")[:16]
    qweight=torch.zeros(32)
    for family in ("circuit","gru"):
        core=build(family,1)
        ref=objective(core,training_data(plain,None),False)
        short=m.objective(core,u,keep&False)
        match=m.objective(core,u,keep)
        torch.testing.assert_close(short,ref,rtol=2.e-6,atol=1.e-6)
        assert abs(float((match-short).detach()))>1.e-6
        updated,steps=m.learn(copy.deepcopy(core),1,"matched",2)
        control,stage=m.learn(copy.deepcopy(core),1,"short",2)
        assert (steps[0]["words"],steps[0]["surfaces"])==(stage[0]["words"],stage[0]["surfaces"])
        assert not torch.equal(control.hold.weight,updated.hold.weight)
        for s in (updated,control):
            assert torch.equal(core.location.weight[-1],s.location.weight[-1])
            assert torch.equal(core.local.weight,s.local.weight)
            assert torch.equal(core.local.bias,s.local.bias)
            assert torch.equal(core.location.bias[-1],s.location.bias[-1])
        p,v=m.before(updated,pairs,True)
        s,t=m.before(updated,[m.replace(r,shown=r.twin,target=("",)*5) for r in pairs],True)
        assert torch.equal(p,s) and torch.equal(v,t)
        s,t=m.before(updated,pairs,True,True)
        assert torch.equal(p,s) and not torch.equal(v,t)
        assert m.valid_options(updated,qweight,pairs,p,v)[1].shape==(len(pairs)*5,)
        p,v=m.before(updated,pairs,False)
        s,t=m.probe.before(updated,pairs,"intact")
        assert torch.equal(p,s) and torch.equal(v,t)
        print(family,"ok")


if __name__=="__main__":
    test()
