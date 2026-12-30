"""FADEWIRE. Rigorous sufficient sizes with every source history left free."""
from functools import lru_cache
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import masswire_bound as ar

S=ar.S
START=4
LAST=128


def mean(idle,k,e):
    """Outward rounding on endpoints multiplied by S. None denotes infinity."""
    a,b=idle
    assert 0<=a<=b<=S and k>=0
    if e is None or k==0:
        return idle
    assert e>=0
    n=1<<e
    h=min(k,n)
    return a*(n-h)//n,ar.up(b*(n-h)+S*h,n)


def sequence(r):
    for j in range(2*r+1):
        for tick in range(4):
            lit=tick!=3
            def form(site):
                bits=(0,int(site==j and lit),int(j==0 and lit),
                      int(j>0 and lit),0,int(not lit))
                return tuple(ar.ONE if v else ar.ZERO for v in bits)
            extra=0 if tick else (1 if j==0 else 2)
            yield tuple(form(site) for site in (-1,2*r-1,2*r)),extra


def inside(a,b):
    return b[0]<=a[0]<=a[1]<=b[1]


def status(gap):
    left,right=gap
    assert left<=right
    return int(left*10**6>S)-int(right*10**6 < -S)


def bound(cell,ticks,e):
    state=(ar.ZERO,)*3
    h=ar.ZERO
    k=0
    for flags,extra in ticks:
        m=mean(state[0],k,e)
        group={}
        new=[]
        for a,cue in zip(state,flags,strict=True):
            key=a,cue
            if key not in group:group[key]=cell(a,m,h,cue)
            new.append(group[key])
        state=tuple(new)
        assert all(inside(p,(0,S)) for p in state)
        h=ar.ratio(ar.plus(h,ar.times(m,9)),10)
        k+=extra
    return ar.times(ar.sub(state[1],state[2]),12)


def find(cell,r):
    schedule=list(sequence(r))
    queries={}
    @lru_cache(maxsize=None)
    def test(e):
        gap=bound(cell,schedule,e)
        if e is not None:queries[e]=gap
        return gap
    ref=test(None)
    pref=status(ref)
    assert pref!=0
    if status(test(LAST))==0:
        result=0
        chosen=test(LAST)
        below=None
    else:
        left,right=START-1,LAST
        while right-left>1:
            m=(left+right)//2
            if status(test(m))==0:left=m
            else:right=m
        chosen=test(right)
        below=test(left) if left>=START else None
        assert status(chosen)==pref and (not below or status(below)==0)
        result=right
    prior=(-12*S,12*S)
    for j in sorted(queries):
        assert inside(queries[j],prior) and inside(ref,queries[j])
        prior=queries[j]
    return dict(r=r,sign=pref,biaslo=ref[0],biashi=ref[1],
                exponent=result,low=chosen[0],high=chosen[1],
                checked=int(below is not None),
                prevlow=below[0] if below else 0,prevhigh=below[1] if below else 0,
                probes=len(queries)+1)
