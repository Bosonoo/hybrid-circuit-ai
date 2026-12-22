"""Synthetic checks before retrospective assessment. No writer outputs are used."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import safekeep_cell as c

def test():
    rails=c.rc.alphabet()
    old=c.blank()
    z=lambda s:c.rc.probe(rails,s)[0]
    b,n=c.advance(rails,old,"Lime\n,Blue...!?42?")
    assert not np.any(old) and n==2
    assert np.array_equal(b[-2],z("lime")) and np.array_equal(b[-1],z("BLUE"))
    assert c.best(b,z("! blue. "))==1 and c.best(b,z("123"))==0
    assert np.array_equal(c.advance(rails,b,"")[0],b)
    long,m=c.path(rails,["lime","ink "*31,"soup"])
    assert m==33 and c.best(long,z("lime"))<c.THRESHOLD
    p=c.compare(rails,["Lime","Blue"],["Lime","Orange"],["Ink","Blue"],z("blue"))
    assert p["hard"]==p["reversed"]==p["exchange"]==1 and p["prior"]<c.THRESHOLD
    assert p["unrelated"]<c.THRESHOLD and p["rotated"]<c.THRESHOLD
    for threshold,take in ((.875,0),(.87499,1)):
        v=c.branches((-1.,.5),.25,-.1,dict(p,hard=threshold))
        assert set(v)==set(c.ARMS) and v["hard"]==take and v["match"]==1 and v["original"]==0
        assert c.branches((-1.,.5),.5,.1,dict(p,hard=threshold))["hard"]==0
    gains=[dict(panel="one",j=j,draw=0,event=e) for j in range(48) for e in ("suggest","commit")]
    rows=[dict(direct=0,own=1,direct_reply="",own_reply="",direct_stale=0,direct_imagined=0,
              own_stale=0,own_imagined=0) for _ in gains]
    a=c.summary(gains,[c.choice(r,1) for r in rows])
    assert a["repairs"]==a["bound"]==48 and a["threshold"] and a["needed"]==2
    rows[2]["own_imagined"]=1
    assert not c.summary(gains,[c.choice(r,1) for r in rows])["threshold"]


if __name__=="__main__":
    test()
    print("SAFEKEEP finite state, source, saturation, threshold, paired gates OK")
