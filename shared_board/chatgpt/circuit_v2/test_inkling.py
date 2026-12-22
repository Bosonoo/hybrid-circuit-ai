"""Check the exact launch contact, label independence and counterfactual costs."""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import inkling_run as r
from inkling_run import c,old


def test():
    g=np.random.default_rng(332322)
    rows=[dict(event=e,match=(j%2)*.92,peak=g.random(),own=1,direct=j%2)
        for e in old.EVENTS for j in range(48)]
    w=c.train(rows,1)
    assert w["match"][0]<0
    # Outcomes outside the two name practice panels have no effect.
    assert w==c.train([dict(y,own=0,direct=1) if y["event"] not in c.NAMES else y for y in rows],1)
    x=g.random((8,7))
    banks=old.cell.charged(8)
    banks[:4,:-1]=1.
    z=np.ones((8,64))
    live,v=old.cell.current(x,banks,z,c.install(w))
    assert np.isfinite(live).all() and list(live>0.)==[False]*4+[True]*4
    assert np.array_equal(live,old.cell.current(1-x,banks,z,c.install(w))[0])
    for j,k in enumerate(v):
        d=c.compare(w,k,x[j,2],0.,1)
        assert int(live[j]>0.)==d["match"]
        assert set(d)==set(c.ARMS)
    b={"match":[0.,0.],"peak":[0.,0.],"shuffle":[0.,0.]}
    assert c.compare(b,.5,0.,.1,1)["fixed"]==0
    assert c.compare(b,.5,0.,.1,1)["match"]==0
    print("INKLING",r.protocol())


if __name__=="__main__":
    test()
