"""VERGEWIRE. Recover a score without observing the actual size of the errors.

The parameters K and the nominal noise ceiling are fixed before the population
is selected. Only the independent channel, not the decoder, receives an error
fraction. Positive entries of the scaled continuous table are indexed sparsely.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import gridwire_edge as edge
import markwire as mw
import ridgewire as rw
from gridwire import channels


def step(K,x,p):
    assert K>0
    return min(K*x,F(1,2))/(p+1) if p>1 else 0


def receive(j,signals,x,extra,amount):
    # The only path through which the error setting influences the results.
    n=len(signals)
    total=[0]*len(signals[0])
    for row,u in enumerate(signals):
        for i,a in enumerate(u):
            assert 0<=a<=1
            total[i]+=a*(extra if extra and row+1==n else 1)
    return [x*(a+amount(j,i))for i,a in enumerate(total)]


def check_peak(q,centers,x,t):
    # Absolute distances above the midpoint level need no sign extraction.
    h=x*(1+t)/2
    peaks=[max(0,h-abs(q-c))for c in centers]
    assert sum(v>0 for v in peaks)==1
    return max(peaks),peaks.index(max(peaks))


def binary(word,measures,x,idle):
    # Arithmetic at P=1. Every candidate digit can occur on this scale.
    T=len(measures)
    v=word%(1<<(T+1))
    before=x
    for j in range(T,0,-1):
        on,v=divmod(v,1<<j)
        if not on:continue
        next_v=0
        for i,y in enumerate(measures[j-1]):
            z=x*(1 if i==0 else 2) if i<j else 0
            row=edge.centered(y,x,z,1,idle)
            c,bit=check_peak(row-x*((v>>i)&1),[0,x],x,0)
            before=min(before,c)
            next_v+=bit<<i
        assert next_v<1<<j
        v=next_v
    assert v in (0,1)
    return (2*v-1)*before


def opening(words,x,extra,idle,noise,k,m):
    history=[]
    for j in range(1,k+2):
        emissions=[]
        for w in words:
            d=[(w>>i)&1 if i<j else 0 for i in range(m)]
            emissions.append(d if (w>>j)&1 else [idle*(1-v)for v in d])
        history.append(receive(j,emissions,x,extra,noise))
        yield tuple(binary(w,history,x,idle) for w in words)


def plain(words,k,m,x,idle,extra,noise,t):
    p=edge.levels(k,m)
    rho=F(p-1,2*p)*(1+t/2)
    a=k//m
    flags=[]
    path=[]
    H=x
    for j in range(1,k+1):
        signals=[]
        for w in words:
            r=[F(d,p-1)for d in edge.earlier(w,j,m,p)]
            signals.append(r if (w>>j)&1 else [idle*(1-u)for u in r])
        row=receive(j,signals,x,extra,noise)
        full=0
        for i,y in enumerate(row):
            z=x*sum((1<<r)*(1 if h==0 else 2) for r in range(a) if (h:=a*i+r)<j)
            v=edge.centered(y,x,z,p-1,idle)
            recovered=mw.dot(mw.greedy(v,x,rho,a+1))
            assert abs(v-recovered)<=x*rho and recovered%x==0
            full+=recovered*p**i
        opener=x*((full//x)%2)
        first=min(H,opener)
        literal=(full-opener)/2
        path.append(literal+first*(1<<(j-1))-mw.dot([min(opener,u)for u in flags]))
        flags.append(first)
        H-=first
        yield tuple(mw.from_sums(w%(1<<(j+1)),j,path,x,[0]*j)for w in words)
    # Terminal contact. The untouched case needs only one special test.
    assert H in (0,x)
    scale=1+t if H==0 else 1-t
    def send(w):
        label=mw.code(w%(1<<(k+1)),k+1)
        if label==p**m:return [p]*m
        return [d*scale for d in mw.digits(label,m,p-1)]
    signals=[]
    for w in words:
        row=[F(d,p)for d in send(w)]
        signals.append(row if (w>>(k+1))&1 else [idle*(1-u)for u in row])
    center=[]
    for i,y in enumerate(receive(k+1,signals,x,extra,noise)):
        total=p*H+scale*mw.dot([2*x-v for v in flags[i*a:(i+1)*a]])
        center.append(edge.centered(y,x,total,p,idle))
    def result(w):
        if not (w>>(k+1))&1:return mw.from_sums(w%(1<<(k+1)),k,path,x,[0]*k)
        others=[v-x*d for v,d in zip(center,send(w),strict=True)]
        if H:
            mid=others[0]-x*(p-(1+t)/2)
            return max(-x,min(x,mid))
        least=x
        label=0
        for i,c in enumerate(others):
            level,d=check_peak(c,[q*x*(1+t)for q in range(p)],x,t)
            least=min(least,level)
            label+=d*p**i
        last=mw.from_sums(2*label,k,path,x,[0]*k)
        return max(-least,min(least,last))
    yield tuple(result(w) for w in words)


@dataclass(frozen=True)
class Lifted(rw.Channel):
    K:int=1

    def center(self,y,x,idle):
        if not self.bound:return super().center(y,x,idle)
        t=step(self.K,x,self.p)
        r=F(self.bound,2*self.p)*(1+t/2)
        z=edge.centered(y,x,x*self.total,self.bound,idle)
        width=(2*self.bound).bit_length()
        out=mw.dot(mw.greedy(z,x,r,width))
        assert abs(out-z)<=r*x and out%x==0
        return out

    def level(self,z,x,own):
        if self.bound:return x,z//x-own
        t=step(self.K,x,self.p)
        f=lambda d:x*self.adjusted(d,t*(self.p+1))
        q=z-f(own)
        candidates=[d for d in range(self.p+1)if d not in (self.low,self.high)]
        h,i=check_peak(q,[f(d)for d in candidates],x,t)
        return h,candidates[i]


class Scaled(rw.History):
    def __init__(self,plan,x,K):
        super().__init__(plan,x)
        self.K=K

    def prepare(self):
        return [Lifted(b.p,b.i,b.bound,b.total,b.low,b.high,self.K)
                for b in super().prepare()]

    def mark(self,word):
        j=len(self.history)
        mass=self.x
        v=mw.code(word%(1<<(j+1)),j+1)
        while j:
            trade,v=mw.prior(v,j)
            if trade:
                self_code=self.plan.words(j,v)
                channel,z=self.history[j-1]
                other=[]
                for c,s,d in zip(channel,z,self_code,strict=True):
                    h,u=c.level(s,self.x,d)
                    other.append(u)
                    mass=min(mass,h)
                v=self.plan.decode(j,tuple(other))
                assert self.plan.words(j,v)==tuple(other)
            j-=1
        assert v in (0,1)
        return (2*v-1)*mass


def lifted(words,k,m,x,idle,extra,noise,K):
    plan=rw.build(k,m)
    r=Scaled(plan,x,K)
    trial=min(K*x,F(1,2))
    for j in range(1,k+2):
        channel=r.prepare()
        allsignals=[]
        for w in words:
            v=mw.code(w%(1<<j),j)
            symbol=plan.words(j,v)
            on=(w>>j)&1
            allsignals.append([a.transmit(j,v,d,on,trial,idle)
                               for a,d in zip(channel,symbol,strict=True)])
        r.ingest(receive(j,allsignals,x,extra,noise),idle)
        yield tuple(r.mark(w)for w in words)


def simulate(words,k,m,idle,extra,K,noise):
    assert k>=0 and m>0 and idle in (0,1) and K>=1 and extra>=0
    x=F(1,len(words)+extra)
    sites=list(words)+[0]*bool(extra)
    p=channels((1<<k)+1,m)
    if p==1:
        yield from opening(sites,x,extra,idle,noise,k,m)
    elif k%m==0:
        yield from plain(sites,k,m,x,idle,extra,noise,step(K,x,p))
    else:
        yield from lifted(sites,k,m,x,idle,extra,noise,K)
