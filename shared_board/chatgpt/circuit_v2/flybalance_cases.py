"""FLYBALANCE. Unpractised matched ending pairs, same schedule as FLYMAP."""
from pathlib import Path
import random
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import flymap_cases as m

PANELS=("short","long","double")


def pairs(n):
    assert n in PANELS
    r=random.Random(491033)
    known=m.c.plans(False)
    hidden=m.c.plans(True)
    r.shuffle(known)
    r.shuffle(hidden)
    rng=random.Random(2431209)
    out=[]
    for a,b in hidden[448:576]:
        prefix=tuple(rng.randrange(15)+15*int(rng.randrange(3)==0)for _ in range(45))
        before={"short":(),"long":prefix[-21:],"double":prefix}[n]
        out.append((before+a,before+b))
    assert len(out)==128
    return out


def panel(n):
    trials=pairs(n)
    return m.c.streams(list(range(6))*256,[u for g in trials for u in g for _ in range(6)])


def audit():
    forbidden={s[-3:] for n in ("transfer","long","fresh")for g in m.prior(n)for s in g}
    forbidden.update(s[-3:]for g in m.cases("fresh")for s in g)
    assert len(forbidden)==896
    forbidden.update(m.c.pools()[0])
    fresh={s for g in pairs("short")for s in g}
    assert len(fresh)==256 and not forbidden.intersection(fresh)
    for a,b,c in zip(*(pairs(k)for k in PANELS),strict=True):
        assert sorted(a[0])==sorted(a[1])and a[0]!=a[1]
        assert len(b[0])==24 and len(c[0])==48
        for j in range(2):assert a[j]==b[j][-3:] and b[j]==c[j][-24:]
    for k in PANELS:
        x,y,ends=panel(k)
        assert x.shape[1:]==(1536,16) and x.shape[0]==ends[-1]+1
        last=y[-1].reshape(128,2,6)
        assert ((last[:,0]!=last[:,1]).sum(1)==3).all()
        assert (last.sort(-1).values==last.new_tensor(range(6))).all()
    return len(fresh)


if __name__=="__main__":
    assert not sys.flags.optimize
    print(audit())
