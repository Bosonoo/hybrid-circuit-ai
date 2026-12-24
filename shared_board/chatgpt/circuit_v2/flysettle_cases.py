"""FLYSETTLE. Sequential notebook exchanges, independent endings and schedule controls."""
import random
from functools import lru_cache
import torch
import flymap_cases as reserved
from flyfold_cases import c
import flypulse_run as pulse


PANELS=("transfer","blank","six","long","new24","new48","rest","slow")


@lru_cache(None)
def cases(n):
    if n=="blank":return pulse.decks()["transfer"]
    if n in pulse.PANELS:return pulse.decks()[n]
    assert n in PANELS
    order=random.Random(491033)
    known=c.plans(False)
    hidden=c.plans(True)
    order.shuffle(known)
    order.shuffle(hidden)
    rng=random.Random(927109)
    out=[]
    for a,b in hidden[448:576]:
        pre=tuple(rng.randrange(15)+15*int(rng.randrange(3)==0)for _ in range(45))
        z=pre[-21:] if n=="new24" else pre
        out.append((z+a,z+b))
    assert len(out)==128
    return out


def panel(n):
    if n in ("transfer","blank","six"):return c.panel(n)
    if n=="long":return pulse.stream("long")
    ordered=[u for g in cases(n)for u in g for _ in range(6)]
    x,y,e=c.streams(list(range(6))*256,ordered,8 if n=="rest" else 0)
    if n=="slow":
        # All new events, regardless of their type. Opening unchanged.
        part=x[4:].view(48,4,1536,16)
        x=torch.cat((x[:4],part[:,[0,1,2,2,3]].flatten(0,1)))
        e=[3+5*j for j in range(49)]
    return x,y,e


def verify():
    seen={seq[-3:] for n in ("transfer","long","fresh") for pair in reserved.prior(n)for seq in pair}
    seen.update(seq[-3:]for pair in reserved.cases("fresh") for seq in pair)
    unseen={seq[-3:] for pair in cases("new48") for seq in pair}
    assert len(seen)==896 and len(unseen)==256 and not seen&unseen and not unseen&set(c.pools()[0])
    x,y,e=panel("new48")
    for n in ("slow","rest"):
        u,v,w=panel(n)
        assert torch.equal(v,y) and len(w)==49 and w[-1]+1==len(u)
        assert torch.equal(u[w],x[e])and torch.equal(u[[t-1 for t in w]],x[[t-1 for t in e]])
        if n=="rest":
            assert torch.equal(x,torch.cat((u[:-12],u[-4:])))
            assert u[-12:-4,:,15].eq(1).all()
        else:
            assert len(u)==244
            assert torch.equal(x[4:],u[4:].view(48,5,1536,16)[:,[0,1,2,4]].flatten(0,1))
    for (u,v),(a,b)in zip(cases("new24"),cases("new48")):
        assert u==a[-24:] and v==b[-24:] and a[:-3]==b[:-3]
    assert torch.equal(y[-1].reshape(-1,6).sort(-1).values,torch.arange(6)[None,:].expand(256,-1))
    return len(unseen)
