"""WAKEWIRE. The online stopping cost and the two sharp coefficients."""
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from math import comb
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parent))
import wakewire as w


def continue_gain(j,m,q):
    """Expected regret of selecting now minus waiting once and then selecting."""
    assert j>=2 and m>=0 and 0<q<=1
    p0=(1-q)**m
    p1=m*q*(1-q)**(m-1) if m else 0
    return 16*(1-p0)-12*p1-(16*j-28)*p0


def chain(T,q):
    """Backward computation with exact fractions and an independent rule."""
    assert isinstance(q,F) and 1<=T and 0<q<=1
    value={}
    step={}
    for j in range(T,1,-1):
        for m in range(T-j+1):
            after=sum(comb(m,a)*q**a*(1-q)**(m-a)*w.regret(j+a,j)
                      for a in range(m+1))
            assert after==16*m*q-12*(1-(1-q)**m)
            later=(1-q)**m*w.regret(j,0)+sum(q*(1-q)**(d-1)*value[j+1,m-d]for d in range(1,m+1))
            assert (after<=later)==(continue_gain(j,m,q)<=0)
            step[j,m]=after<=later
            value[j,m]=min(after,later)
    cost=sum(((t-1)*q*q*(1-q)**(t-2)*value[2,T-t] for t in range(2,T+1)),F())
    return cost,step


def opt(T,q):
    penalty,step=chain(T,q)
    def scale(terminal):
        return sum(comb(T,j)*q**j*(1-q)**(T-j)*w.third(j,j if j>=2 else 0,terminal)
                   for j in range(T+1))
    a,b=scale(True),scale(False)
    assert a>=b>=b-penalty
    return a,b,b-penalty,penalty,step


def walk(T,q,step,reverse=False):
    """Independent enumeration of all flag strings using the selected policy."""
    assert T<=12
    sums=[F()]*4
    hist={}
    for flags in product((1,0) if reverse else (0,1),repeat=T):
        k=sum(flags)
        weight=q**k*(1-q)**(T-k)
        j=b=0
        for t,x in enumerate(flags,1):
            j+=x
            if x and j>=2 and not b and step[j,T-t]:
                b=j
        a=w.third(k,k,True)
        h=w.third(k,k)
        result=w.third(k,b)
        label=(k,b)
        hist[label]=hist.get(label,0)+1
        for i,v in enumerate((a,h,result,h-result)):
            sums[i]+=weight*v
    assert sum(hist.values())==2**T and not any(0<b<2 or b>k for k,b in hist)
    return tuple(sums),hist


def backward(T,q):
    """Independent decision tree. Do not collapse equivalent prefixes."""
    assert T<=12
    def visit(t,j,b):
        if t==T:return F(w.regret(j,b))
        branch=visit(t+1,j+1,b)
        if not b and j>=1:
            branch=min(branch,visit(t+1,j+1,j+1))
        return (1-q)*visit(t+1,j,b)+q*branch
    return visit(0,0,0)


def calendar(k,b,terminal,rev):
    outcomes=[0,0,0]
    counts=[0,0,0]
    mass=[0,0,0]
    collision=[0,0,0]
    for d,v,kind,o,c in sorted(w.shapes(k),reverse=rev):
        assert len(c)==2*k-d
        assert all(sum(i in a for a in c)==2 for i in range(1,k+1))
        hit,ret=w.play(k,c,b,terminal)
        loss=2+ret-hit
        assert ret==2*(kind=="repeat")
        assert 0<=loss==w.expected(k,d,kind,o,b,terminal),(k,b,terminal,d,kind,o,loss)
        outcomes[d]+=v*loss
        collision[d]+=v*ret
        counts[d]+=1
        mass[d]+=v
    assert outcomes[:2]==[0,0]
    assert counts==[1,comb(k,2),comb(k,2)+4*comb(k,3)+3*comb(k,4)]
    assert mass==[1,4*comb(k,2),2*comb(k,2)+32*comb(k,3)+48*comb(k,4)]
    assert collision==[0,0,2*k*(k-1)]
    coefficient=collision[2]-outcomes[2]
    assert coefficient==w.third(k,b,terminal)
    return dict(k=k,task="last"if terminal else "all",selected=b,calendars=sum(counts),
                pairs=counts[2],mass=mass[2],returns=collision[2],loss=outcomes[2],
                third=coefficient)


def calendar_rows(limit,rev):
    out=[]
    for k in sorted(range(1,limit+1),reverse=rev):
        for b in sorted([0,*range(2,k+1)],reverse=rev):
            out.append(calendar(k,b,False,rev))
        out.append(calendar(k,k if k>1 else 0,True,rev))
    return sorted(out,key=lambda o:(o["k"],o["task"],o["selected"]))


def online_rows(rev):
    results=[]
    policies=[]
    for t in sorted([*range(1,13),16,24],reverse=rev):
        for q in sorted(map(F,("1/10","1/4","1/2","3/4","9/10","1")),reverse=rev):
            a,h,b,c,d=opt(t,q)
            if t<=12:
                sums,hist=walk(t,q,d,rev)
                assert sums==(a,h,b,c) and backward(t,q)==c
            top=dict(t=t,q=str(q))
            row=dict(**top,strings=2**t if t<=12 else 0,end=str(a),advance=str(h),
                     whole=str(b),loss=str(c))
            results.append(row)
            for j in range(2,t+1):
                cut=max(m for m in range(t-j+1)if d[j,m])
                assert all(d[j,m]==(m<=cut)for m in range(t-j+1))
                policies.append(dict(**top,j=j,left=cut))
    key=lambda v:(v["t"],F(v["q"]),v.get("j",0))
    return sorted(results,key=key),sorted(policies,key=key)
