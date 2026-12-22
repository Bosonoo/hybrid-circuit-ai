"""INTENTLINE. Check changed coordinates, recipient direction and response criteria."""
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from intentline_run import cases,N,LEVELS,LOCK,control,roll,setup,old


def test():
    assert cases.lock()==LOCK
    torch.set_num_threads(1)
    group=(torch.arange(N*128,dtype=torch.float32).view(N,128),torch.randn(N,128),
           torch.randn(N,1),torch.ones(N,1))
    s=((torch.rand(N,23),),group,(torch.rand(N,128),))
    anchor=old.fingerprint(s)
    for n in LEVELS:
        t=control(s,n)
        assert t[0] is s[0] and t[-1] is s[-1]
        assert t[1][1] is s[1][1] and t[1][2] is s[1][2]
        assert torch.equal(t[1][0],s[1][0].roll(-4,0) if n=="other" else s[1][0])
        assert t[1][3].eq(1. if n in ("ordinary","other") else 0. if n=="quiet" else 1.5).all()
        if n=="ordinary":
            assert old.fingerprint(t)==anchor
    assert old.fingerprint(s)==anchor
    for p in cases.PANELS:
        assert torch.equal(roll(1,p,0),roll(1,p,0))
        assert not torch.equal(roll(1,p,0),roll(1,p,1))
    x=cases.assignment("cross",0)
    body="Willa the {job} went to fetch the {item}.".format(**x)
    y=dict(ids=[9],reason="end",text=body,blocked=0)
    grade=cases.grade("cross",0,y)
    assert grade["success"] and grade["line"] and not grade["donor"]
    assert cases.grade("cross",8,y)["donor"]
    assert cases.grade("brief",0,dict(y,text="OK"))["success"]
    assert not cases.grade("brief",0,dict(y,text="OK",reason="limit"))["success"]
    assert cases.grade("single",1,dict(y,text="here I am and "*3))["repeated"]
    print(LOCK)
    if len(sys.argv)>1:
        root=Path(sys.argv[1])
        for family in old.PARENTS:
            s=setup(root,family,1)
            print(family,s["size"],s["engine"],len(s["draws"]))


if __name__=="__main__":
    test()
