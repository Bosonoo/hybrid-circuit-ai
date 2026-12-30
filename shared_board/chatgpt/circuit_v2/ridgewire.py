"""RIDGEWIRE. Closed-interval noisy exchange with no divisibility condition for P>=7.

The optimized simulator works with indices of active finite-table entries.
For each discrete decision on a measured scalar it checks a nonzero plateau
of the continuous test, including the clearance from every other legal band.
The public decoder does not receive addresses, desired bits or noise signs.
"""
from collections import deque
from dataclasses import dataclass
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations_with_replacement, product
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from gridwire import channels
from markwire import code,prior

# Each column is in chronological order from low bit to high bit.
LO=(1,5,3)
HI=(2,6,7)
LZERO=0
HZERO=4
LOW=frozenset((*LO,LZERO))
R=(0,1,4,2,7)


def possible(A,B,C):
    # A and B are retained mark counts. C counts the overlap. Over-allow
    # arbitrary background zeros; only the nonzero counts need exact values.
    assert A in (1,2)and B in (1,2)and 0<=C<=min(A,B)
    for i,j in combinations_with_replacement(range(5),2):
        if j==4 and (i==4 or A*B<4):
            continue
        y=[int(i==d)+int(j==d)for d in range(4)]
        c=[3,A-C,B-C,C]
        if any(u>v for u,v in zip(y,c)):continue
        a=[t-u for t,u in zip(c,y)]+y
        upper=sum(a[d]for d in (*HI,HZERO))
        assert upper==B-C+y[0]+y[3]
        support=frozenset(d for d,v in enumerate(a)if v)
        yield i,j,upper,support


@lru_cache(None)
def public_gaps(A,B,C,s,h):
    # s is the integer received in the r table, h is the separate S
    # indicator when available. At the crowded endpoint h is absent.
    rows=[]
    for i,j,q,u in possible(A,B,C):
        if h is not None and h!=int(j==4):continue
        cost=R[i]+R[j]-(7 if h==1 else 0)
        if cost==s:rows.append((q,u))
    assert rows and len({q for q,_ in rows})==1
    support=set().union(*(u for q,u in rows))
    missing=lambda partition:next(k for k,d in enumerate(partition,1)if d not in support)
    if len(rows)==2:
        assert h is None and s==8 and C==0
        return rows[0][0],3,3
    assert len(rows)==1
    return rows[0][0],missing(LO),missing(HI)


def free(d,p,t):
    """Compatibility graph for an ordinary word's triple t."""
    if t in LOW:
        if 2*d>p:return False
        return not 1<=d<=3 or t==LO[d-1]
    if 2*d<p:return False
    return not 1<=p-d<=3 or t==HI[p-d-1]


def inject(candidates):
    # A shortest augmenting path with deterministic tie breaking.
    current={}
    out=[]
    for i in range(len(candidates)):
        queue=deque([i])
        visited={i}
        parent={}
        found=False
        while queue and not found:
            u=queue.popleft()
            for d in candidates[u]:
                if d in parent:continue
                parent[d]=u
                if d not in current:
                    while True:
                        v=parent[d]
                        current[d]=v
                        if v==i:
                            out.append(d)
                            break
                        d,out[v]=out[v],d
                    found=True
                    break
                v=current[d]
                if v not in visited:
                    queue.append(v)
                    visited.add(v)
        if not found:raise ValueError("no augmenting path")
    assert len(out)==len(current)and all(current[d]==i for i,d in enumerate(out))
    return tuple(out)


def digit7(t):
    if t in LO:return 1+LO.index(t)
    if t in HI:return 6-HI.index(t)
    return 0 if t==LZERO else 7


def digitbook(k,m,p):
    assert p>=8 and k>=3*m and p**m<=2**k<(p+1)**m
    z=(0,)*m
    record={}
    rows=[]
    choices=[[i for i in range(p+1)if free(i,p,t)]for t in range(8)]
    for w in range(1<<k):
        low=w%8**m
        if low not in record:
            tags=[low//8**i%8 for i in range(m)]
            record[low]=tuple(u for u in product(*(choices[d]for d in tags))if u!=z)
        rows.append(record[low])
    return inject(rows)+(z,)


@dataclass(frozen=True)
class Plan:
    k:int
    m:int
    p:int
    groups:int
    book:tuple

    @property
    def T(self):
        return self.k+1

    def words(self,j,v):
        assert 1<=j<=self.T and 0<=v<=1<<(j-1)
        # v is the erased ordinary code, or the extra untouched opener.
        h=int(v==1<<(j-1))
        w=0 if h else v
        if j>3*self.groups and self.p>7:
            return self.book[1<<self.k if h else w]
        digits=[0]*self.m
        nd=min(self.groups,(j-1)//3)
        for a in range(nd):
            t=w//8**a%8
            digits[a]=digit7(t)if self.p==7 else t
        field=w//8**nd
        if nd==self.groups:
            assert self.p==7 and field<4
            digits[-1]=2*field+h
        elif self.p==7:
            digits[nd]=(0,field,R[field])[(j-1)%3]
            digits[-1]=h
        elif j%3==1:
            digits[nd]=h
        elif j%3==2:
            digits[nd]=field+4*h
        else:
            crowded=j==self.m*3
            digits[nd]=7 if crowded and h else R[field]
            if not crowded:digits[nd+1]=h
        return tuple(digits)

    def decode(self,j,a):
        nd=min(self.groups,(j-1)//3)
        if self.p>7 and nd==self.groups:
            w=lookup(self.k,self.m).get(tuple(a))
            assert w is not None
            return (1<<(j-1))if w==1<<self.k else w
        w=sum((DIGIT7.index(a[h]) if self.p==7 else a[h])*8**h for h in range(nd))
        d=a[nd]
        if nd==self.groups:
            q,h=divmod(a[-1],2)
        elif self.p==7:
            q,h=(R.index(d)if j%3==0 else d),a[-1]
        elif j%3==1:q,h=0,d
        elif j%3==2:h,q=divmod(d,4)
        elif j==self.m*3:q,h=(0,1)if d==7 else (R.index(d),0)
        else:q,h=R.index(d),a[nd+1]
        return (1<<(j-1))if h else w+q*8**nd


DIGIT7=tuple(digit7(t)for t in range(8))


@lru_cache(None)
def build(k,m):
    p=channels((1<<k)+1,m)
    if p<7:raise ValueError("see the other endpoint constructions")
    if p==7:return Plan(k,m,p,k//3,())
    return Plan(k,m,p,m,digitbook(k,m,p))


@lru_cache(None)
def lookup(k,m):
    return {u:v for v,u in enumerate(build(k,m).book)}


@dataclass(frozen=True)
class Channel:
    p:int
    i:int
    bound:int
    total:int
    low:int=0
    high:int=0

    def adjusted(self,d,x):
        assert d!=self.low and d!=self.high and 0<=d<=self.p and self.bound==0
        offset=2*d-(0 if d<self.low else self.p if d<self.high else 2*self.p)
        return d+x*offset/(2*(self.p+1))

    def transmit(self,j,v,d,on,x,idle):
        if self.bound:
            assert 0<=d<=self.bound<self.p
            t=F(d,self.bound)
            return t if on else idle*(1-t)
        w=0 if v==1<<(j-1) else v
        base=int((w>>3*self.i)%8 in LOW)
        if not on:return idle*base
        t=self.adjusted(d,x)/self.p
        assert 0<=t<=1 and (t<=F(1,2) if base else t>=F(1,2))
        return (1+idle)*t+idle*(base-1)

    def center(self,y,x,idle):
        # Returns exact scaled digit sum for a preliminary channel,
        # raw analog sum (with scaled error) otherwise.
        total=self.total*x
        d=self.bound
        if not d:
            b=1-total
            return self.p*(y+idle*(2*x-b))/(1+idle)
        value=(d*(y+idle*(2*x-1))+idle*total)/(1+idle)
        radius=d*x/(2*self.p)
        # Unique nonzero index in the preliminary plateau decoder.
        r=(value+x/2)//x
        assert 0<=r<=2*d
        assert abs(value-r*x)<=radius<x/2
        return r*x

    def partner(self,z,x,d):
        if self.bound:
            q=z//x-d
            assert 0<=q<=self.bound and z==(q+d)*x
            return q
        received=z-x*self.adjusted(d,x)
        u=x*x/(self.p+1)
        excluded=(self.low,self.high)
        r=(received+x/2)//x
        # Adjustments have size < 1/2. More distant digits cannot
        # overlap even the support of the tent. Check the neighbors too.
        nearby=[a for a in range(max(0,r-2),min(self.p,r+2)+1) if a not in excluded]
        offset=[abs(received-x*self.adjusted(a,x))for a in nearby]
        mass=[max(0,min(u,x/2+u-v))for v in offset]
        assert all(t==0 or t==u for t in mass) and sum(mass)==u
        return nearby[mass.index(u)]


class History:
    def __init__(self,plan,x):
        self.plan,self.x=plan,x
        self.raw=[]
        self.wide=[]
        self.sp=1
        self.tail=0
        self.history=[]

    def prepare(self):
        p,m=self.plan.p,self.plan.m
        j=len(self.history)+1
        if p>=8 and j>m*3:return self.wide.copy()
        if p==7:
            out=self.wide.copy()
            out.extend(Channel(7,i,6,0)for i in range(len(out),m))
            if j<=self.plan.groups*3:
                i=(j-1)//3
                r=(j-1)%3
                z=0 if r==0 else self.A if r==1 else self.rsum()
                out[i]=Channel(p,i,6,z)
            out[-1]=Channel(p,m-1,6,self.sp+2*self.tail)
            return out
        out=[Channel(p,i,7,total)for i,total in enumerate(self.raw)]
        i=len(out)
        if j%3==1:z=self.sp
        elif j%3==2:z=self.A+4*self.sp
        else:z=self.rsum()+(7*self.sp if j==3*m else 0)
        out.append(Channel(p,i,7,z))
        if j%3==0 and j<3*m:out.append(Channel(p,i+1,7,self.sp))
        out.extend(Channel(p,a,7,0)for a in range(len(out),m))
        return out

    def rsum(self):
        return self.A-self.C+4*(self.B-self.C)+2*self.C

    def ingest(self,observations,idle):
        # No clean observation enters this routine. Metadata use only
        # preliminary sums. Integer indices stand for x-scaled indicators.
        x=self.x
        channels=self.prepare()
        p=self.plan.p
        j=len(self.history)+1
        zz=tuple(ch.center(y,x,idle)for ch,y in zip(channels,observations,strict=True))
        self.history.append((channels,zz))
        if j>3*self.plan.groups:
            if p==7 and j<self.plan.T:
                h=(zz[-1]//x)%2
                self.sp-=h
                self.tail+=(2-h)<<(j-3*self.plan.groups-1)
            return
        i=(j-1)//3
        s=zz[i]//x
        if p==7:h=zz[-1]//x
        elif j%3==1:h=s
        elif j%3==2:h,s=divmod(s,4)
        elif j<3*self.plan.groups:h=zz[i+1]//x
        else:h=None
        if h is not None:
            self.sp-=h
            assert h in (0,1)and self.sp in (0,1)
        if j%3==1:self.A=2-h
        elif j%3==2:self.C,self.B=s,2-h
        else:
            q,a,b=public_gaps(self.A,self.B,self.C,s,h)
            self.wide.append(Channel(p,i,0,q,a,p-b))
            if h is not None:self.raw.append(self.A+2*self.B+4*(2-h))

    def output(self,word):
        j=len(self.history)
        x=self.x
        v=code(word%(1<<(j+1)),j+1)
        while j:
            on,v=prior(v,j)
            if on:
                sender=self.plan.words(j,v)
                ch,z=self.history[j-1]
                vector=tuple(a.partner(y,x,d)for a,y,d in zip(ch,z,sender,strict=True))
                v=self.plan.decode(j,vector)
                assert vector==self.plan.words(j,v)
            j-=1
        assert v in (0,1)
        return (2*v-1)*x*x/(self.plan.p+1)


def simulate(words,k,m,idle,fault,extra=0):
    """Yield all represented sites' scores after each exchange. If extra>0,
    the final evaluation site in the returned vector represents every extra
    participant, inactive throughout. fault is a callable bounded by one.
    """
    assert min(words)>=0 and sum(w&1 for w in words)==1 and extra>=0
    assert max(words)<1<<(k+2)and idle in (0,1)
    plan=build(k,m)
    x=F(1,len(words)+extra)
    radius=x*(1+idle)/(2*plan.p)
    decoder=History(plan,x)
    sites=list(words)+[0]*bool(extra)
    for j in range(1,k+2):
        ch=decoder.prepare()
        assert len(ch)==m
        emitted=[0]*m
        count=0
        for site,w in enumerate(sites):
            v=code(w%(1<<j),j)
            d=plan.words(j,v)
            assert plan.decode(j,d)==v
            on=(w>>j)&1
            count+=on
            for i,c in enumerate(ch):
                value=c.transmit(j,v,d[i],on,x,idle)
                assert 0<=value<=1
                emitted[i]+=value*(extra if site==len(words)else 1)
        assert count==2
        noise=[fault(j,i) for i in range(m)]
        assert all(abs(y)<=1 and isinstance(y,(int,F)) for y in noise)
        decoder.ingest([x*y+t*radius for y,t in zip(emitted,noise,strict=True)],idle)
        yield tuple(decoder.output(w)for w in sites)
