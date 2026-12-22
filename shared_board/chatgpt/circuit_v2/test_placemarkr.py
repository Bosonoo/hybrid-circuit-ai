"""PLACEMARKR. Test threshold edges and unchanged controls."""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import placemarkr_run as r
from placemarkr_run import cell as c


def test():
    assert np.array_equal(c.signal(np.array([-1,0,.75,.875,1])),[0.,0.,0.,.5,1.])
    rng=np.random.default_rng(6391)
    x=rng.random((192,32))
    s=rng.integers(-8,9,(192,2))/8.
    keys=list(c.TARGETS)*48
    utility=(s[:,0]<.875).astype(float)
    z=np.zeros(192)
    old=c.previous.learn(x,s,keys,utility,1)
    new=c.learn(x,s,keys,utility,1)
    a=c.previous.control(old,x,s,-s,z)
    b=c.control(new,x,s,-s,z)
    assert all(np.array_equal(a[m],b[m]) for m in ["early","fixed","never","always","cue"])
    assert not np.array_equal(a["full"],b["full"])
    assert all(np.isfinite(v).all() for v in b.values())
    assert len(new["add"])==35 and len(new["full"])==99
    rows=[dict(panel=v,j=j,task=k,draw=d,utility=2*d-1,look=d,eligible=int(j<7))
         for v in r.task.PANELS for j in range(12) for k in c.TARGETS for d in (0,1)]
    assert r.paired(rows)==dict(both=56,helpful=56,harmful=0,opposite=56)
    print("PLACEMARKR",r.seal(),"OK")


if __name__=="__main__":
    test()
