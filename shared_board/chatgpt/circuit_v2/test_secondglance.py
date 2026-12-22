"""SECONDGLANCE. Spot tests independent of language checkpoints."""
from pathlib import Path
from itertools import product
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import secondglance as audit


def test():
    assert audit.tail([1]*12)==1
    assert audit.tail([-1]*12)==4096
    assert audit.tail([1]+[0]*11)==2048
    assert audit.tail([0]*12)==4096
    delta=[3,1,-2,0,3,2,1,-3,0,0,2,-1]
    assert audit.tail(delta)==sum(sum(x*y for x,y in zip(s,delta))>=sum(delta)
                                   for s in product((-1,1),repeat=12))
    # A high peak by itself should never force a look on a memory-only test.
    w=[0.]*16
    w[7]=-2.
    assert audit.drive(w,[0.,1.,.99,.98,0.,.99,0.],-.5)==1.
    assert audit.drive(w,[0.,1.,.02,.01,0.,.01,5.],-.5)==1.
    assert audit.drive(w,[0.,1.,.02,.01,0.,.01,5.],.5)==-1.
    no=dict(hit=0,other=0)
    yes=dict(hit=1,other=0)
    sample=dict(distinct=1,legible=1,peer=1,answers=dict(
            paper=yes,none=no,blank=no,rival=dict(no,other=1)))
    assert audit.effect(sample,1)["strict"]==1
    assert audit.effect(sample,0)["hit"]==0
    assert audit.effect(dict(sample,peer=0),1)["strict"]==0
    sample["answers"].update(none=yes,paper=no)
    assert audit.effect(sample,1)["spoiled"]==1
    assert all(audit.opposite(audit.opposite(k))==k for k in audit.TRIALS)
    if "--public" in sys.argv:
        assert audit.public()%44==0
    print("Decision, exchange, strict support and cluster arithmetic verified.")


if __name__=="__main__":
    test()
