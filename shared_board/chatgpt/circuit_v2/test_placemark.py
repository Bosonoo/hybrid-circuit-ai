"""PLACEMARK. Deterministic numerical checks independent of study trials."""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import placemark_run as r
from placemark_run import cell,task,exam


def test():
    c=cell
    a=c.alphabet()[:,:c.W]
    start=c.initial()
    x=c.charge(a,start,"Lily took Flo to the village. It got dark.")
    assert np.array_equal(x[:c.W],c.sign("Lily")) and np.array_equal(x[c.W:2*c.W],c.sign("village"))
    y=start
    for g in ("Li","ly took F","lo to the vill","age",". It got dark","."):
        y=c.charge(a,y,g)
    assert np.array_equal(x,y) and np.array_equal(start,c.initial())
    assert not c.charge(a,start,"No ending yet")[c.LAST]
    y=c.charge(a,start,". . George said 'Hello'!")
    assert np.array_equal(y[c.W:2*c.W],c.sign("hello"))
    assert c.compare(x[None],[{"text":"Lily!"}])[0,0]==1.
    assert not c.sign(" "*16+"late").any()
    rng=np.random.default_rng(9451)
    q=rng.random((192,32))
    s=rng.random((192,2))
    order=list(c.TARGETS)*48
    goals=(s[:,0]<.5).astype(float)
    t=c.learn(q,s,order,goals,1)
    controls=c.control(t,q,s,-s,np.zeros(192))
    assert np.array_equal(controls["full"],c.contact(t["full"],q,s))
    assert np.array_equal(controls["reverse"],c.contact(t["full"],q,s[:,::-1]))
    assert np.array_equal(controls["peer"],c.contact(t["full"],q,-s))
    assert all(a.shape==(192,) and np.isfinite(a).all() for a in controls.values())
    assert c.SIZE==52 and len(c.ROUTES)==11
    rows=[]
    for panel in task.PANELS:
        for d in (0,1):
            for j in range(task.N):
                for k in c.TARGETS:
                    rows.append(dict(panel=panel,draw=d,j=j,task=k,question="q",look=d,
                          direct=0,selected=d,repaired=d,spoiled=0,strong=d,changed=0,utility=d))
    y=exam.tally(rows)
    assert y["pairs"]==y["better"]==96 and y["worse"]==0 and y["cost10"]==864
    print("PLACEMARK",r.seal(),"traces, costs, pairing, controls OK")


if __name__=="__main__":
    test()
