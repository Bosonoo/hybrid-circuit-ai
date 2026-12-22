"""CHECKGAIN. Fit separation and matched intervention checks, reproducible offline."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import checkgain as c


def test():
    assert c.ridge([(1.,1.)],[0.,1.])==[.5,0.]
    w=c.ridge([(-1.,1.)],[-1.,1.])
    assert w==[0.,2./3.]
    rows=[dict(level=0.,similar=x,steps=4,transfer=0,panel="fresh",gain=x,
             target="name",look_chosen=0,look_probability=0) for x in (-1,1)]
    model=c.train(rows)
    yes,v=c.decide(model,rows[1],rows[0])
    no,other=c.decide(model,dict(rows[1],gain=-1,success=0,story="different",target="line"),rows[0])
    assert yes==no and v==other
    assert yes["fit"] and not yes["exchange"]
    rows[0]["transfer"]=1
    try:
        c.train(rows)
    except ValueError:
        pass
    else:
        raise AssertionError("leak")
    base=dict(j=1,target="name",panel="single",strict=0,fresh=0,old=0)
    a=dict(base,fit=1,gain=1,success=0)
    b=dict(base,fit=0,gain=-1,success=1)
    v=c.compare([a,b],"fit")
    assert v["toward"]==1 and v["utility10"]==v["oracle10"]==19
    v=c.compare([dict(a,fit=0),dict(b,fit=1)],"fit")
    assert v["away"]==1 and v["utility10"]==-1
    assert c.compare([a,b],"old")["equal"]==1


def test_public():
    data=c.audit(c.HERE/"metrics")
    assert len(data["outcomes"])==18
    assert len(data["predictions"])==192*sum(v["eligible"] for v in data["outcomes"])
    for r in data["comparisons"]:
        assert r["oracle10"]>=r["utility10"]
        assert r["toward"]+r["away"]+r["equal"]==r["pairs"]<=r["n"]//2
    for r in data["predictions"]:
        for arm in c.CONTACTS+("exchange",):
            assert (float(r["value_"+arm])>0)==r[arm]


if __name__=="__main__":
    test()
    if "--public" in sys.argv:
        test_public()
    print("CHECKGAIN checks passed")
