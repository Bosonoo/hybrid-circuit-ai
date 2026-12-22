"""MIDCLAUSE. A pending word, an earlier trace and a forecast made before that word."""
from pathlib import Path
import sys
import re
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import motif_cell as old
from book_reply import OFFSET

ARMS=("both","forecast","rotated","shift","lag","fixed","never")
RARE=.001
PEAK=.12
CUT=.5
SHIFT=7
PREFIX=re.compile(" ?([A-Z])")


def channel(word):
    j=ord(word[0])-65
    assert 0<=j<26
    return j


def wiring(decode):
    """Read each piece on its own, dropping any mass outside the capital channels."""
    table=torch.full((4096,),26,dtype=torch.long)
    for k in range(OFFSET,4096):
        v=decode([k])
        m=PREFIX.match(v)
        if m:
            table[k]=channel(m.group(1))
        assert len(old.WORD.findall(v))<=1
    assert set(table.tolist())==set(range(27))
    return table


def projection(p,table):
    # The distribution is on the CPU. Never pass the sample or generator to this function.
    assert p.ndim==2 and p.shape[-1]==len(table)
    return p.new_zeros((len(p),27)).scatter_add_(1,table.expand_as(p),p)[:,:26]


def compare(candidates,currents,previous,contacts,arm):
    assert arm in ARMS
    n=len(candidates)
    assert currents.shape==previous.shape==(n,26) and contacts.shape[0]==n
    q=previous if arm=="lag" else currents
    if arm=="shift":
        q=np.roll(q,SHIFT,axis=1)
    rare=q[np.arange(n),candidates]
    leaders=q.copy()
    leaders[np.arange(n),candidates]=-np.inf
    top=leaders.max(axis=1)
    changed=contacts[:,int(arm=="rotated")]<CUT
    ask=(rare<=RARE)&(top>=PEAK)
    if arm=="never":
        return np.zeros(n,dtype=bool)
    if arm=="fixed":
        return changed
    if arm=="forecast":
        return ask
    return changed & ask


def histories(s):
    assert s.ndim==2 and s.shape[1]==26
    return np.concatenate((np.zeros((1,26)),s))[:-1]


def count(arm,z,names,currents,alternate,added,updates,starts):
    """Rows are already in stream order. The test site does not gate the ordinary alarm."""
    lag=histories(currents)
    calls=compare(names,currents,lag,z["normal"],arm)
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
    changed,plain,introduced,exchanged=map(int,compare(new,cur,prev,z["sites"],arm))
    assert calls[k]==plain
    before=int(np.any(calls[:k]))
    mid=False
    if len(updates):
        assert len(updates)==len(starts)==1
        mid=bool(compare(starts,updates,lag[k:k+1],z["intermediate"],arm)[0])
    b.update(point=int(z["positions"][k]),prior=before,noticed=changed,hit=changed*(1-before),
        same_initial=same,unchanged=plain,net=changed*(1-before)*(1-plain),donor=exchanged,
        suppressed=changed*(1-exchanged),decoy=int(bool(mid or introduced)),
        insert_first=int(bool(before or mid or introduced)),correct_mass=float(currents[k,names[k]]),
        other_mass=float(currents[k,alternate]),leader=float(currents[k].max()),
        introduced_mass=float(added[alternate]),risk=float(z["sites"][0,0]))
    return b


FIELDS="words candidates valid alarm calls prior noticed hit same_initial unchanged net donor suppressed decoy insert_first".split()


def summary(rows):
    out={}
    for a in ARMS:
        w=[r for r in rows if r["arm"]==a]
        out[a]=dict(n=len(w),**{k:sum(r[k] for r in w) for k in FIELDS})
    return out


def gate(out):
    y=out["both"]
    def beats(other):
        return y["hit"]>=other["hit"]+3 and y["alarm"]<=other["alarm"]
    return int(y["valid"]>=12 and 2*y["hit"]>=y["valid"] and y["alarm"]<=4 and
               10*y["decoy"]<=y["valid"] and 2*y["suppressed"]>=y["noticed"] and
               beats(out["shift"]) and beats(out["lag"]))
