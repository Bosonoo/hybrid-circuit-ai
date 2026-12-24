"""FLYONSET. Variable-duration counterfactuals with event time kept in the examiner."""
from functools import lru_cache
import torch
import random
import flycontact_cases as prev
from flyswap_cases import streams,plans,PAIRS

NAMES=("transfer","six","refthree","reffour","refmixed","refreverse","refsixpulse",
       "short","constant","mixed","reverse","longpause","single","double","merged","noise")
OLD=NAMES[:7]
NEW=NAMES[7:12]
TINY=NAMES[12:]


@lru_cache(None)
def deck():
    pick=random.Random(491033)
    a,b=plans(False),plans(True)
    pick.shuffle(a)
    pick.shuffle(b)
    r=random.Random(620821)
    width=random.Random(123979)
    space=random.Random(246671)
    q=[]
    for x,y in b[768:792]:
        lead=tuple(r.randrange(15)+15*int(r.randrange(3)==0)for _ in range(93))
        u=list(range(1,9))*12
        v=list(range(1,5))*24
        width.shuffle(u)
        space.shuffle(v)
        q.append((lead+x,lead+y,tuple(u),tuple(v)))
    held={s[-3:]for z in q for s in z[:2]}
    assert not held&{v for p in b[:768]for v in p}
    assert len(held)==48 and len(q)==24
    return q


def short(k):
    start=list(range(6))*30
    events=[(j,)for j in range(30)for _ in range(6)]
    x,y,e=streams(start,events)
    a=x[:4]
    stim=x[4:5].repeat(6,1,1)
    blank=x[-1:]
    if k=="double":
        frame,right,ends=streams(start,[q+q for q in events])
        assert torch.equal(right[-1],y[0])
        return frame,right,torch.tensor(ends)[:,None].expand(-1,180)
    if k=="noise":stim[1::2,:,6:12]*=.96
    # Omit the invisible boundary in both the observation and the score.
    # The merged pair has the same light as single and different final truth.
    shown=torch.cat((a,stim,blank))
    if k=="merged":y[-1]=y[0]
    return shown,y,torch.tensor([3,10])[:,None].expand(-1,180)


def get(q):
    if q in OLD:return prev.panel(q.removeprefix("ref"))
    if q in TINY:return short(q)
    assert q in NEW
    length=6 if q=="short"else 96
    start=list(range(6))*48
    choices=[s[-length:]for z in deck()for s in z[:2]for _ in range(6)]
    frame,y,e=streams(start,choices)
    u=torch.tensor([z[2][-length:]for z in deck()]).T.repeat_interleave(12,1)
    v=torch.tensor([z[3][-length:]for z in deck()]).T.repeat_interleave(12,1)
    if q=="reverse":u=u.flip(0)
    if q=="constant":u.fill_(3)
    if q!="longpause":v.fill_(1)
    width=torch.cat((torch.full((1,len(start)),3),u))
    gap=torch.cat((torch.ones((1,len(start)),dtype=torch.long),v))
    last=(width+gap).cumsum(0)-1
    tick=torch.arange(int(last.max())+1)[:,None].expand(-1,len(start))
    case=torch.arange(len(start))[None,:]
    idx=torch.searchsorted(last.T.contiguous(),tick.T.contiguous()).T.clamp_max(length)
    blank=tick>last[idx,case]-gap[idx,case]
    light=frame[4*idx+3*blank.long(),case]
    assert torch.equal(light[last,case],frame[3::4])
    assert torch.equal(light[last-gap,case],frame[::4])
    assert torch.equal(light[...,15].bool(),blank)
    return light,y,last
