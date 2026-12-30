"""PLANEWIRE. Three exchanges at the exact boundary with affine operations and ReLUs.

No measured variable is multiplied by another in the local protocol. The
environment computes the means. Sites use only rational multiples, offsets,
min and max. The case table is independent of population and measurements.
"""
from fractions import Fraction as F
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from markwire import code

ORDER=(4,3,1,0,2)
A=F(1,16)


def cut(u,x):
    return min(x,max(0,u))


def metadata():
    # a,b = contact of opening site, c = intersection of the literal pairs.
    for a in range(2):
        for b in range(2):
            for c in range(3):
                if a*b>c or 2-c<abs(a-b):
                    continue
                # Retained incidence for the opener's first contact.
                joint=c-a*b
                n1=2-a-joint
                n2=2-(1-a)*b-joint
                s=(1-a)*(1-b)
                counts=(s,joint,n1,0,n2)  # slot 3 is the default site
                assert min(counts)>=0
                if s:holder=0
                elif a:holder=4 if joint else 2
                else:holder=1 if joint else 4
                assert counts[holder]==1
                yield (a,b,c),counts,holder


def slopes(counts,h):
    # Slopes scaled by A, before a correction to the common offset.
    delta=[0]*5
    R=0
    if h==0 and counts[1]:
        if counts[1]>1:
            assert not counts[4]
            delta[1:4]=[1,1,1]
            R=F(-3,2)
        else:
            delta[1]=1
            R=F(-1,2)
    elif h==4:
        assert not counts[0]
        delta[1:4]=[-1,-1,-1]
        R=F(3,2)
    elif h in (1,2):
        assert not counts[h-1]
        delta[h]=-1
        delta[h+1]=1
        R=F(-1,2)
    return tuple(delta),R


def casebook():
    rows=[]
    for signals,counts,h in metadata():
        delta,R=slopes(counts,h)
        # z0 denotes the average idle voltage after removing the default
        # x-sized slope times the count of exceptional sites. No site
        # needs to evaluate that second-order term or divide by x.
        beta=-A*R/sum(counts)
        z0=sum((3-i)*c for i,c in enumerate(counts))*F(1,4)+beta
        left=F(1,4)if h>0 and (h-1==3 or counts[h-1]) else F(1,2)
        rights=tuple(F(1,4) if h<4 and (h+1==3 or counts[h+1]>int(d==h+1))
                     else F(1,2)for d in range(5))
        rows.append((signals,h,delta,beta,z0,left,rights))
    return tuple(rows)


BOOK=casebook()


def send(word,j,x,hist):
    """word contains just opening and own flags. j=1,2,3."""
    earlier=word%(1<<j)
    on=(word>>j)&1
    if j<3:
        f=F(earlier,(1<<j)-1)
        return f if on else 1-f
    d=ORDER.index(code(earlier,3))
    base=F(d,4)if on else F(4-d,4)
    return base+sum(mass*(int(d==3)*beta+on*A*delta[d])
                    for mass,(_,_,delta,beta,_,_,_)in zip(hist,BOOK,strict=True))


def observe(x,y1,y2):
    # Pair totals of literal words, including the opener as the low bit.
    z1=(y1-1+3*x)/2
    z2=(3*(y2-1)+11*x)/2
    def tent(z,j,r):return cut((x/2-abs(z-j*x))/(F(1,2)-r),x)
    return tuple(min(tent(z1,a,F(1,8)),tent(z2,b+2*c,F(3,8)))
                 for (a,b,c),*rest in BOOK)


def sign(x,hist,word,y):
    earlier=word%8
    on=(word>>3)&1
    d=ORDER.index(code(earlier,3))
    pos=neg=0
    for mass,(_,h,_,_,z0,left,right)in zip(hist,BOOK,strict=True):
        if on and d==h:
            vote=-x
        elif on:
            residual=y-F(1,4)-(z0+F(h+d,2)-2)*x
            vote=min(residual+left*x,right[d]*x-residual)
        else:
            vote=x if h==d else -x
        pos=max(pos,min(mass,vote))
        neg=max(neg,min(mass,-vote))
    return pos-neg


def simulate(words,noise,extra=0):
    """A deterministic channel with any normalized noise in [-1,1]."""
    assert min(words)>=0 and max(words)<16 and sum(w&1 for w in words)==1
    assert len(noise)==3 and all(isinstance(q,(int,F))and abs(q)<=1 for q in noise)
    x=F(1,len(words)+extra)
    assert x<=F(1,2)and extra>=0
    sites=list(words)+[0]*bool(extra)
    reports=[]
    hist=()
    before=[]
    for j in (1,2,3):
        assert sum((w>>j)&1 for w in words)==2
        voltages=[send(w%(2<<j),j,x,hist)for w in sites]
        assert min(voltages)>=0 and max(voltages)<=1
        result=(sum(voltages[:len(words)])+(voltages[-1]*extra if extra else 0))*x
        reports.append(result+noise[j-1]*x/4)
        if j==1:
            current=cut(((reports[0]-1+3*x)/2-x/8)*F(4,3),x)
            before.append(tuple(2*(current if w&2 and w%2==0 else
                                   x if w%4==1 else 0)-x for w in sites))
        if j==2:
            hist=observe(x,*reports)
            assert hist.count(x)==1 and sum(hist)==x
            before.append(tuple(sign(x,hist,w%8,0) for w in sites))
    return (*before,tuple(sign(x,hist,w,reports[-1])for w in sites))
