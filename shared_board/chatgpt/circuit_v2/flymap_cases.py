"""FLYMAP. Matched new ending pairs for the anatomical comparison."""
from pathlib import Path
import sys,random
sys.path.insert(0,str(Path(__file__).resolve().parent))
from flyfold_cases import c,pairs as prior

PANELS=("transfer","fresh","double")


def cases(n):
    if n=="transfer":return prior(n)
    assert n in ("fresh","double")
    order=random.Random(491033)
    known=c.plans(False)
    hidden=c.plans(True)
    order.shuffle(known)
    order.shuffle(hidden)
    rng=random.Random(1807417)
    out=[]
    for a,b in hidden[320:448]:
        p=tuple(rng.randrange(15)+15*int(rng.randrange(3)==0)for _ in range(45))
        q=p if n=="double" else p[-21:]
        out.append((q+a,q+b))
    assert len(out)==128
    return out


def panel(n):
    if n=="transfer":return c.panel(n)
    trials=cases(n)
    return c.streams(list(range(6))*256,[u for g in trials for u in g for _ in range(6)])


def check():
    seen={s[-3:] for n in ("transfer","long","fresh") for group in prior(n) for s in group}
    new={s[-3:] for group in cases("fresh") for s in group}
    assert len(new)==256 and len(seen)==640 and not seen&new
    assert not new&set(c.pools()[0])
    for (u,v),(l,r) in zip(cases("fresh"),cases("double")):
        assert u==l[-24:] and v==r[-24:] and len(l)==len(r)==48
        assert l[:-3]==r[:-3] and u!=v and sorted(u)==sorted(v)
    for k in PANELS:
        x,y,e=panel(k)
        assert x.shape[1:]==(1536,16)
        end=y[-1].reshape(128,2,6)
        assert ((end[:,0]!=end[:,1]).sum(1)==3).all()
        assert (end.sort(-1).values==end.new_tensor(range(6))).all()
    return len(new)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize and len(sys.argv)==1
    print("FLYMAP suffix check",check())
