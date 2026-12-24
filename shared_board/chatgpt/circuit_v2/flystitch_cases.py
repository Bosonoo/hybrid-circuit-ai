"""FLYSTITCH. All 96 exchange cues per update are identical under both layouts."""
from pathlib import Path
import sys
import random
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import flybalance_cases as earlier
from flyswap_run import c,seal

LENGTHS=(3,12,24,48,96)


def practice(i,j):
    a,b,ends=c.training(i,j)
    # Join consecutive rows, use only the first of every four openings.
    # Recover the exact supplied swap sequence from the two lit participants.
    raw=a[4::4].transpose(0,1).reshape(8,12,16)
    pair=raw[:,:,6:12].numpy()
    look=np.zeros((6,6),dtype=int)
    for k,(s,t)in enumerate(c.PAIRS):look[s,t]=k
    assert np.all(pair.sum(-1)==2)
    idx=np.nonzero(pair)[2].reshape(8,12,2)
    actions=look[idx[:,:,0],idx[:,:,1]]+15*raw[:,:,14].numpy().astype(int)
    starting=a[0,::4,:6].argmax(-1).numpy()
    x,y,where=c.streams(starting,actions)
    assert x.shape==(52,8,16) and y.shape==(13,8)
    assert torch.equal(x[:4],a[:4,::4])
    assert torch.equal(x[4:].reshape(4,12,8,16).permute(1,2,0,3).reshape(12,32,16),a[4:])
    assert torch.equal(y[:4],b[:,::4])
    assert not set((actions%15).flatten().tolist())&c.HIDDEN
    return x,y,where,seal(a,b)


def pairs(n):
    assert n in LENGTHS
    chooser=random.Random(491033)
    known,hidden=c.plans(False),c.plans(True)
    chooser.shuffle(known)
    chooser.shuffle(hidden)
    r=random.Random(9181321)
    out=[]
    for a,b in hidden[576:704]:
        p=tuple(r.randrange(15)+15*int(r.randrange(3)==0)for _ in range(93))
        out.append(((p+a)[-n:],(p+b)[-n:]))
    assert len(out)==128
    return out


def panel(n):
    deck=pairs(n)
    cases=[seq for pair in deck for seq in pair for _ in range(6)]
    x,y,ends=c.streams(list(range(6))*256,cases)
    assert torch.equal(x[4:],x[4:,::6].repeat_interleave(6,1))
    assert torch.equal(y.view(n+1,-1,6).sort(-1).values,y[0].view(1,-1,6).expand(n+1,-1,-1))
    last=y[-1].view(128,2,6)
    assert ((last[:,0]!=last[:,1]).sum(-1)==3).all()
    return x,y,ends


def audit():
    assert earlier.audit()==256
    exclude={s[-3:]for n in ("transfer","long","fresh")for g in earlier.m.prior(n)for s in g}
    exclude.update(s for deck in (earlier.m.cases("fresh"),earlier.pairs("short"))for group in deck for s in (group[0][-3:],group[1][-3:]))
    assert len(exclude)==1152
    exclude.update(c.pools()[0])
    new={s for group in pairs(3)for s in group}
    assert len(new)==256 and not new&exclude
    for n in LENGTHS:
        assert pairs(n)==[(a[-n:],b[-n:])for a,b in pairs(96)]
        x,y,e=panel(n)
        assert len(x)==e[-1]+1==4*(1+n)
        assert x.shape[1:]==(1536,16)
    for i in range(1,4):
        for j in (1,100,101,512):practice(i,j)
    return len(new)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    print(audit())
