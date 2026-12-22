"""MIDCLAUSER. One existing rival must be supported by a stored initial."""
from pathlib import Path
import sys
from typing import NamedTuple
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import midclause_cell as base
from midclause_cell import old,channel,projection,wiring,RARE,PEAK,CUT,SHIFT,histories,FIELDS

ARMS=("earlier","first","recent","turned","shift","lag","both","never")
RATE=old.fly.DROP
STRONG=.5


class Past(NamedTuple):
    early: np.ndarray
    first: np.ndarray
    recent: np.ndarray
    gain: float


def blank():
    return Past(np.zeros(26),np.zeros(26),np.zeros(26),1.)


def step(h,w):
    # All words age the charge. Only a title word supplies a nonzero target.
    v=np.zeros(26)
    if old.TITLE.fullmatch(w):
        v[channel(w)]=1.
    y=h.early+h.gain*(v-h.early)
    return Past(y,v if h.gain==1. else h.first,v,h.gain*RATE)


def walk(state,text,limit=None):
    pre=[]
    for i,t in enumerate(old.WORD.finditer(text)):
        if limit is not None and i==limit:
            break
        word=t.group()
        if old.TITLE.fullmatch(word) and state.gain<1.:
            pre.append(state)
        state=step(state,word)
    return pre,state


def history(book,limit=None):
    start=walk(blank(),book.get("opening",{}).get("text",""))[1]
    return walk(start,book["story"]["text"],limit)


def compare(candidates,currents,previous,contacts,arm,past):
    assert arm in ARMS and len(past)==len(candidates)
    style=arm if arm in ("shift","lag","never") else "both"
    flag=base.compare(candidates,currents,previous,contacts,style)
    if arm in ("both","never") or not len(past):
        return flag
    q=previous.copy() if arm=="lag" else currents.copy()
    if arm=="shift":
        q=np.roll(q,SHIFT,axis=1)
    q[np.arange(len(q)),candidates]=-np.inf
    index=q.argmax(1)
    slot={"first":1,"recent":2}.get(arm,0)
    z=np.stack([h[slot] for h in past])
    if arm=="turned":
        z=np.roll(z,SHIFT,axis=1)
    if arm=="earlier":
        # At .25 decay the total subsequent charge can never reverse the first.
        assert np.array_equal(z>=STRONG,np.stack([h.first for h in past])>0.)
    return flag & (z[np.arange(len(q)),index]>=STRONG)


def count(arm,z,names,currents,alternate,added,updates,starts,past,peer,phrase):
    """Rows are already in stream order. The test site does not gate the ordinary alarm."""
    lag=histories(currents)
    calls=compare(names,currents,lag,z["normal"],arm,past)
    loc=np.flatnonzero(calls)
    k=z["point"]
    e=int(z["eligible"])
    b=dict(words=z["n"],candidates=len(names),valid=e,alarm=int(len(loc)>0),calls=int(calls.sum()),
           first=int(z["positions"][loc[0]]) if len(loc) else 0,point=0,prior=0,noticed=0,hit=0,
           same_initial=0,unchanged=0,net=0,donor=0,suppressed=0,decoy=0,insert_first=0,
           correct_mass=-1.,other_mass=-1.,leader=-1.,introduced_mass=-1.,risk=-1.)
    if not e:
        assert k==-1
        return b
    same=int(names[k]==alternate)
    assert z["positions"][k]>old.CUT
    assert added.shape==(26,) and updates.shape==(len(z["intermediate"]),26)
    # Site order in MOTIF is substitution, natural word, introduced word, trace exchange.
    new=np.array([alternate,names[k],alternate,alternate])
    cur=np.stack((currents[k],currents[k],added,currents[k]))
    prev=np.stack((lag[k],lag[k],updates[-1] if len(updates) else lag[k],lag[k]))
    more,after=walk(past[k],phrase)
    assert len(more)==len(starts)
    sites=[past[k],past[k],after,peer]
    changed,plain,introduced,exchanged=map(int,compare(new,cur,prev,z["sites"],arm,sites))
    assert calls[k]==plain
    before=int(np.any(calls[:k]))
    mid=False
    if len(updates):
        assert len(updates)==len(starts)==1
        mid=bool(compare(starts,updates,lag[k:k+1],z["intermediate"],arm,more)[0])
    b.update(point=int(z["positions"][k]),prior=before,noticed=changed,hit=changed*(1-before),
        same_initial=same,unchanged=plain,net=changed*(1-before)*(1-plain),donor=exchanged,
        suppressed=changed*(1-exchanged),decoy=int(bool(mid or introduced)),
        insert_first=int(bool(before or mid or introduced)),correct_mass=float(currents[k,names[k]]),
        other_mass=float(currents[k,alternate]),leader=float(currents[k].max()),
        introduced_mass=float(added[alternate]),risk=float(z["sites"][0,0]))
    return b


def summary(rows):
    out={}
    for a in ARMS:
        w=[r for r in rows if r["arm"]==a]
        out[a]=dict(n=len(w),**{k:sum(r[k] for r in w) for k in FIELDS})
    return out


def gate(out):
    x=out["earlier"]
    y=out["both"]
    earlier=dict(out,both=x)
    return int(base.gate(earlier) and x["alarm"]+10<=y["alarm"] and x["hit"]+2>=y["hit"])
