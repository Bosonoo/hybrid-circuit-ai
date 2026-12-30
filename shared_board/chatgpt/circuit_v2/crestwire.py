"""CRESTWIRE. Four digit levels from a pair of previous contacts.

Symbolic implementation of a finite scaled circuit. The channel uses exact
rational arithmetic. The decoder checks the margins to the actual decision
bands, then indexes just the positive entries of the corresponding tables.
All time and component indices in this file start at zero.
"""
from fractions import Fraction as F
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from markwire import code,prior


def bit(w,i):
    return (w>>i)&1


def binary(w,d):
    return [bit(w,j) for j in range(d)]


def value(d):
    return sum(t<<j for j,t in enumerate(d))


def representatives(dots):
    return tuple(all(dots[j][i]!=2 for j in range(i)) for i in range(len(dots)))


def intersection(s,count,shared):
    """How many of the pair carry both i and h? h has at most two sites."""
    possible=[c for c in range(shared+1)if 0<=s-2*c<=count-shared]
    assert 0<=shared<=count<=2 and len(possible)==1
    return possible[0]


def active(g,y,rep,t):
    # Marked increment, measured as a number in [0,3].
    if not y:return 3*g
    return (2+2*t if rep else 2-t)if g else 1+t


def description(v,m,i):
    """g are the first m retained bits. b includes odd check bit, except on S."""
    assert 0<=i<m and 0<=v<=1<<(m+i)
    g=binary(v,m)
    b=binary(v>>m,i)
    b.append(0 if v==1<<(m+i) else 1-sum(b)%2)
    return g,b


def levels(v,m,i,rep,t):
    g,b=description(v,m,i)
    return [active(g[h],b[h],rep[h],t) if h<=i else g[h]*(1+g[i])
            for h in range(m)]


class Reader:
    def __init__(self,m,x,K=1):
        assert m>=1 and 0<x<=F(1,2)and isinstance(x,F)and K>=1
        self.m,self.x=m,x
        self.t=min(K*x,F(1,2))/4
        self.reports=[]
        self.raw=[]
        self.tags=[]
        self.low=x

    def header(self):
        m=self.m
        opener=[row[0]for row in self.raw]
        d=next((h for h,a in enumerate(opener)if a),None)
        self.count=[2-(h==d)for h in range(m)]
        self.dots=[[0]*m for _ in range(m)]
        self.first=[]
        for i,row in enumerate(self.raw):
            self.dots[i][i]=self.count[i]
            for j in range(i):
                hold=row[1+j]-int(d==j and opener[i])
                self.dots[j][i]=self.dots[i][j]=hold
            packed=value(row[1:])
            if d==i:packed+=1<<i
            if d is not None and i>d and opener[i]:packed-=1<<d
            self.first.append(packed)
        self.rep=representatives(self.dots)

    def frame(self):
        # Pairs (diameter, total nominal precontact signal in digit units).
        e,m=len(self.reports),self.m
        if e<m:return [(1,1 if h==0 else 2*int(h<=e))for h in range(m)]
        i=e-m
        return [(3,self.count[h]) if h<=i else (2,self.count[h]+self.dots[i][h])
                for h in range(m)]

    def send(self,w,idle):
        m,e,t=self.m,len(self.reports),self.t
        flag=bit(w,e+1)
        if e<m:
            d=binary(w%(1<<(e+1)),m)
            return tuple(a if flag else idle*(1-a) for a in d)
        i=e-m
        v=code(w%(1<<(e+1)),e+1)
        z=levels(v,m,i,self.rep,t)
        out=[]
        for h,a in enumerate(z):
            if h<=i:
                baseline=1-bit(v,h)
                y=baseline+F(2*a,3)-1 if idle else F(a,3)
                out.append(y if flag else idle*baseline)
            else:
                y=F(a,2)
                out.append(y if flag else idle*(1-y))
        return tuple(out)

    def receive(self,y,idle):
        # The only environment inputs are the means and the opening calibration.
        x,m,e=self.x,self.m,len(self.reports)
        assert len(y)==m
        row=[]
        for obs,(D,c) in zip(y,self.frame(),strict=True):
            if not idle:z=D*obs
            elif D==3:z=3*(obs-1+(c+2)*x)/2
            else:z=(D*(obs-1+2*x)+x*c)/2
            if D<3:
                q=(z+x/2)//x
                assert 0<=q<=2*D
                assert abs(z-x*q)<=D*x*(1+self.t/2)/6<x/2
                row.append(q)
            else:
                row.append(z)
        self.reports.append(row)
        if e<m:
            self.raw.append(row)
            if e==m-1:self.header()
            return
        i=e-m
        self.tags.append([None if h<=i else intersection(r,self.count[h],self.dots[i][h])
                          for h,r in enumerate(row)])

    def split(self,obs,boundary,left,right):
        dist=obs-self.x*boundary
        self.low=min(self.low,abs(dist))
        assert dist
        return left if dist<0 else right

    def lookup(self,row,i,v):
        # v is the ordinary prior label of a retained contact. One never
        # reaches this point needing the deleted bit of an untouched opener.
        m,t=self.m,self.t
        assert v<1<<(m+i)
        own=levels(v,m,i,self.rep,t)
        z=[row[h]-self.x*own[h] if h<=i else row[h]-own[h] for h in range(m)]
        g=[]
        for h in range(m):
            if h>i:
                assert z[h]in (0,1,2)
                g.append(int(z[h]>0))
            elif self.rep[h]:
                g.append(self.split(z[h],3*(1+t)/2,0,1))
            else:
                j=next(q for q in range(h)if self.dots[q][h]==2)
                g.append(g[j])
        b=[]
        missing=[h for h in range(i+1) if g[h]and self.rep[h]]
        for h in range(i+1):
            if h in missing:
                if h!=missing[-1]:
                    a=missing[-1]
                    assert self.dots[h][a]==1
                    b.append(self.tags[h][a])
                else:b.append(None)
            elif not g[h]:b.append(self.split(z[h],(1+t)/2,0,1))
            else:b.append(self.split(z[h],(5-t)/2,1,0))
        if missing:
            b[missing[-1]]=1-sum(z for z in b if z is not None)%2
        if sum(b)%2==0:
            assert not any(g+b)
            return 1<<(m+i)
        return value(g)+(value(b[:-1])<<m)

    def output(self,w):
        e=len(self.reports)
        self.low=self.x
        v=code(w%(1<<(e+1)),e+1)
        for h in range(e-1,-1,-1):
            flag,v=prior(v,h+1)
            if flag:
                if h>=self.m:v=self.lookup(self.reports[h],h-self.m,v)
                elif e>=self.m:v=self.first[h]-v
                else:
                    # Read only the available initial segment.
                    row=self.raw[h]
                    d=next((j for j in range(h+1)if self.raw[j][0]),None)
                    z=value(row[1:])
                    if d==h:z+=1<<h
                    if d is not None and h>d and row[0]:z-=1<<d
                    v=z-v
                assert 0<=v<=1<<h
        seen=self.low
        # The proof gives a scaled max-min circuit. This diagnostic checks
        # the least actual signed distance on its unique path.
        assert v in (0,1)
        return (2*v-1)*seen


def simulate(words,k,m,idle,fault,extra=0,K=1,regime="closed",trace=None):
    assert m<=k<2*m and min(words)>=0 and sum(w&1 for w in words)==1
    assert max(words)<1<<(k+2)and idle in (0,1)and extra>=0
    x=F(1,len(words)+extra)
    public=Reader(m,x,K)
    t=public.t
    s=dict(clean=F(1),half=F(1,2),small=F(1,10**27),closed=F(0),beyond=-t/2)[regime]
    radius=x*(1+idle)*(1-s)/6
    floor=x*(s+t)/2
    sites=list(words)+[0]*bool(extra)
    for e in range(k+1):
        count=0
        raw=[0]*m
        for j,w in enumerate(sites):
            a=public.send(w,idle)
            assert all(0<=r<=1 for r in a)
            count+=bit(w,e+1)
            for h,r in enumerate(a):
                raw[h]+=r*(extra if j==len(words) else 1)
        assert count==2
        noise=[fault(e,h)for h in range(m)]
        assert all(isinstance(v,(int,F))and abs(v)<=1 for v in noise)
        public.receive([x*m0+radius*r for m0,r in zip(raw,noise,strict=True)],idle)
        y=tuple(public.output(w)for w in sites)
        assert all(abs(q)>=floor for q in y)
        if trace:trace(public,sites,floor)
        yield y
