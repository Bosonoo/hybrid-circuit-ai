"""FLYCONTACT. New paired histories under different exposure schedules."""
from functools import lru_cache
import random,torch
import flysettler_cases as parent

OLD=("transfer","blank","six")
FRESH=("short","three","four","mixed","reverse","sixpulse","rename")
PANELS=OLD+FRESH
RENAME=(4,1,3,0,5,2)


@lru_cache(None)
def plans():
    lib=parent.c
    r=random.Random(491033)
    a,b=lib.plans(False),lib.plans(True)
    r.shuffle(a)
    r.shuffle(b)
    r=random.Random(750719)
    t=random.Random(607941)
    ans=[]
    for left,right in b[704:768]:
        lead=tuple(r.randrange(15)+15*int(r.randrange(3)==0)for _ in range(45))
        w=[3,4,5]*16
        t.shuffle(w)
        ans.append((lead+left,lead+right,tuple(w)))
    assert len(ans)==64 and len({q[-3:] for x in ans for q in x[:2]})==128
    assert not {q[-3:]for x in ans for q in x[:2]}&({v[-3:]for u in parent.fresh()for v in u}|set(lib.pools()[0]))
    return ans


def panel(k):
    if k in OLD:return parent.panel(k)
    assert k in FRESH
    n=3 if k=="short"else 48
    events=[s[-n:]for x in plans()for s in x[:2]for _ in range(6)]
    x,y,e=parent.c.streams(list(range(6))*128,events)
    widths=torch.tensor([x[2][-n:]for x in plans()]).T.repeat_interleave(12,1)
    if k in ("three","four","sixpulse"):
        widths=torch.full_like(widths,dict(three=3,four=4,sixpulse=6)[k])
    if k=="reverse":widths=widths.flip(0)
    if k=="short":
        # Each ending has a different length. Insert no synthetic clock
        # or variable blank. Pack equal lengths and gather at the real end.
        return packed(x,y,widths)
    frame,idx=parent.timeline(x,widths)
    if k=="rename":
        order=torch.tensor(RENAME)
        for t in (0,6):frame[...,t:t+6]=frame[...,t+order].clone()
        y=order.argsort()[y]
    return frame,y,idx


def packed(x,y,widths):
    # Padding only after a history has ended. Never read past its last blank.
    n=int((widths.sum(0)+7).max())
    a=torch.zeros((n,x.size(1),16))
    a[...,15]=1.
    j=torch.empty_like(y)
    for length in widths.sum(0).unique():
        use=widths.sum(0)==length
        v,t=parent.timeline(x[:,use],widths[:,use])
        a[:len(v),use]=v
        j[:,use]=t
    return a,y,j
