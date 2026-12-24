"""FLYFOLD. New paired lengths with a shared prefix family."""
import torch
import random
import flypulse_run as pulse
from flyswap_run import c

PANELS=("transfer","blank","six","long","fresh","double")


def pairs(name):
    if name=="blank":return pulse.decks()["transfer"]
    if name in pulse.PANELS:return pulse.decks()[name]
    assert name in ("fresh","double")
    r=random.Random(491033)
    first=c.plans(False)
    allplans=c.plans(True)
    r.shuffle(first)
    r.shuffle(allplans)
    assert allplans[:128]==pulse.decks()["transfer"]
    rng=random.Random(1167953)
    out=[]
    for a,b in allplans[192:320]:
        prefix=tuple(rng.randrange(15)+15*int(rng.randrange(3)==0) for _ in range(45))
        selected=prefix if name=="double" else prefix[-21:]
        out.append((selected+a,selected+b))
    assert len(out)==128
    return out


def panel(name):
    if name in ("transfer","blank","six"):return c.panel(name)
    if name=="long":return pulse.stream(name)
    cases=pairs(name)
    return c.streams(list(range(6))*len(cases)*2,[u for g in cases for u in g for _ in range(6)])


def verify():
    seen=set()
    for case in ("transfer","long","fresh"):
        end={q[-3:] for row in pairs(case) for q in row}
        assert len(end)==len(pairs(case))*2 and not end&seen
        seen|=end
    assert all(a==b[-24:]for g,h in zip(pairs("fresh"),pairs("double"),strict=True)
               for a,b in zip(g,h,strict=True))
    for name in PANELS:
        x,y,e=panel(name)
        assert torch.equal(x[4:],x[4:,::6].repeat_interleave(6,1))
        final=y[-1].reshape(-1,2,6)
        assert torch.equal(final.sort(-1).values,torch.arange(6).expand_as(final))
        assert ((final[:,0]!=final[:,1]).sum(-1)==3).all()
    return len(seen)
