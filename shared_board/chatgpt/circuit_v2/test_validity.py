"""Numerical independence of the dual implementation from a small primal solve."""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import validity_cell as c
import validity_cases as t


def test():
    rng=np.random.default_rng(244)
    for weight in (0.,4.):
        x=rng.normal(size=(18,5))
        y=rng.normal(size=18)
        u=np.arange(6)
        v=u+8
        w,b=c.solve(x,y,u,v,weight,.55)
        a=np.c_[x,np.ones(18)]
        d=a[u]-a[v]
        mat=a.T@a+weight*d.T@d+np.diag([.55]*5+[0.])
        expected=np.linalg.solve(mat,a.T@y+weight*d.T@(y[u]-y[v]))
        assert np.max(abs(expected-np.r_[w,b]))<1.e-10
    for name in c.KINDS:
        u,v=c.pairing(name)
        assert len(u)==192 and len(set(u)|set(v))==384
    assert t.seal()=="05a8443778e55202caed96f03db69cca6101f11bfe2c09021d209b9ed3f51eeb"
    assert len(t.contents())==959
    print("VALIDITY fixtures passed")


if __name__=="__main__":
    test()
    if "--public" in sys.argv:
        import validity_scores
        validity_scores.check()
