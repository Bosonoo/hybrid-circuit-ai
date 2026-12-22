"""Exercise the experiment without seeing any learned evaluation result."""
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from limelight_fit import wire,task,summary,stats,old,LOCK,signature


def test():
    assert task.seal()==LOCK
    for i in (1,2,3):
        schedule=torch.tensor(old.schedule(i)).view(12,4096)
        assert torch.eq(schedule.sort(1)[0],torch.arange(4096)).all()
        assert old.count(old.make(i))==15956
    learned=task.train()
    for pair in task.SETS:
        for row in task.challenge(pair):
            words=row["page"].split(".")[0].replace(",","").split()
            assert row["ending"]==words[-1] and row["place"]!=row["item"]
            assert row["page"].split(".")[0] not in row["page"].split(".")[1]
            assert len(row["page"].split())<32
    x=torch.zeros(2,32,wire.FEATURE)
    x[1,:17,-1]=1.
    x[1,[7,16],-6]=1.
    fast=wire.surface(x,"timely")
    slow=wire.surface(x,"delayed")
    assert torch.equal(wire.surface(x,"local"),x)
    assert fast[1,7,-3]==1 and fast[1,8,-3]==.25 and slow[1,8,-3]==1 and slow[1,12,-3]==.25
    assert wire.surface(x,"advance")[1,4,-3]==.25
    assert not fast[0].ne(0).any() and not slow[1,17:].ne(0).any()
    assert torch.equal(fast[...,:-3],x[...,:-3]) and torch.equal(fast[...,-2:],x[...,-2:])
    x[1,10:,:]=0.
    assert torch.equal(wire.surface(x,"timely")[:,:10],fast[:,:10])
    examples=[dict(j=j,side=d,what=k,spelling=int(j>0 or d==0 or k!="item"),strongest=1,reader_on=1,
              stopped=1,rendered=1) for j in range(48) for d in (0,1) for k in task.TASKS]
    view=stats(examples)
    assert view["complete"]==47 and view["place"]==48 and view["item"]==47
    assert wire.limits(dict.fromkeys(task.HOLD,view))==(1,0)
    print("LIMELIGHT deck, order, boundary, empty, independence and all-eight score OK",LOCK)


if __name__=="__main__":
    test()
