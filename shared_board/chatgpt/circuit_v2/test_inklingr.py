"""Check the exact launch contact, label independence and counterfactual costs."""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import inklingr_run as r
from inklingr_run import c,old


def test():
    g=np.random.default_rng(332322)
    rows=[dict(event=e,match=(j%2)*.92,peak=g.random(),own=1,direct=j%2)
        for e in c.NAMES for j in range(96)]
    w=c.train(rows,1)
    assert w["match"][0]<0
    assert w==c.train(list(rows),1)
    assert len(w)==3 and len(c.install(w))==16
    assert c.install(w)[:7]==[0.]*7 and c.install(w)[8:15]==[0.]*7
    synthetic={mode:[0.,-.10] for mode in c.CONTACTS}
    assert c.compare(synthetic,.2,.8,.4,True)["match"]==0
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
    print("INKLINGR",r.protocol())


if __name__=="__main__":
    test()
