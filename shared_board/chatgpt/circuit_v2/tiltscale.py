"""TILTSCALE. Exact score comparisons, split steps and negative controls.
See TILTSCALE.md. The product weights are integers on a common scale.
"""
from collections import Counter
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations_with_replacement
from math import comb, gcd
from pathlib import Path
import argparse
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from tiltcut import interval
from tiltcut_check import report
from tiltedge import order, band

UNIT=1<<192
LARGE=(5,8,16,33,34,100,1000)
MIX=(F(3,2), F(2), F(7,2), F(16), F(34), F(1000))
QGRID=(F(3,2),2,3,4,8,16,33,34,64,100,1000,1000000)


@lru_cache(maxsize=120000)
def reduced(a,b):
    """ln(a/b) on [1,2] times UNIT. All truncations round downward."""
    assert b<=a<=2*b
    if a==b:
        return 0,0
    # t<=1/3. With a rounded iterate, the error in the next power in
    # units is <= old error/9 + 1/3 + 1, so it stays below two.
    u=(a-b)*UNIT//(a+b)
    square=(a-b)**2*UNIT//(a+b)**2
    ans=0
    for i in range(65):
        ans+=(2*u)//(2*i+1)
        u=(u*square)//UNIT
    # At most five units per summand, and one for the series remainder.
    assert 18*UNIT<8*131*3**131
    return ans,ans+326


LOG2=reduced(2,1)


def bounds(a,b):
    assert min(a,b)>0
    if a<b:
        l,h=bounds(b,a)
        return -h,-l
    n=a.bit_length()-b.bit_length()
    if a<b<<n:
        n-=1
    l,h=reduced(a,b<<n)
    return l+n*LOG2[0],h+n*LOG2[1]


def ln(x):
    return bounds(x.numerator,x.denominator)


def exponent(Q,j):
    return F(Q)**j if j*(Q-1)<=Q else F((Q-1)*j**j,(j-1)**(j-1))


def power(Q,N,m):
    """Return d when N/m is an exact nonnegative integer power."""
    i=0
    a,b=Q.numerator,Q.denominator
    g=gcd(N,m)
    N//=g
    m//=g
    while N>1 and N%a==0:
        N//=a
        i+=1
    return i if N==1 and m==b**i else -1


@lru_cache(maxsize=32000)
def target(Q,p):
    """Return if zero tilt suffices for formula (2), and log endpoints."""
    Q=F(Q)
    T=Q-1
    x,y=ln(1/p)
    a,b=ln(Q)
    if y*T<=a*Q:
        return True,x,y
    if x*T<=b*Q:
        # Uncertain branch only when log bounds overlap. Test exactly.
        k=Q/T
        if (1/p)**k.denominator<=Q**k.numerator:
            return True,x,y
        assert x*UNIT//b>UNIT
        assert False,"Increase log precision at transition"
    d,e=x*UNIT//b,-(-y*UNIT//a)
    # The expression is increasing above the transition. Avoid
    # evaluating a lower rounded argument on the wrong side.
    assert d*T>=UNIT*Q
    lt,ut=ln(T)
    L=UNIT*lt+d*bounds(d,UNIT)[0]-(d-UNIT)*bounds(d-UNIT,UNIT)[1]
    H=UNIT*ut+e*bounds(e,UNIT)[1]-(e-UNIT)*bounds(e-UNIT,UNIT)[0]
    assert L<=H
    return False,L//UNIT,-(-H//UNIT)


def palette(Q,uniform):
    """Tuples of (score, mass numerator), including repeated scores."""
    if uniform:
        q=int(Q)
        if q in (3,4):
            losses=[(0,)+r for r in combinations_with_replacement(range(3),q-1)]
        else:
            assert q in LARGE
            # Combine multiplicities to keep the largest lists short.
            return [((0,q),)]+[((0,m),(-1,q-m)) for m in sorted({1,2,q//2,q-1})]+[
                ((0,1),(-1,1),(-2,q-2))]
        return [tuple((-l,1) for l in case) for case in losses]
    configs=[]
    for base in (Q,(Q+1)/2):
        a,b=base.numerator,base.denominator
        weights=(a*b,(a-b)*b,(a-b)**2)
        assert sum(weights)==a*a
        for values in ((0,-1,-2),(0,-1,-1),(0,0,-1)):
            row=tuple(zip(values,weights,strict=True))
            assert all(Q*w>=sum(weights[i:]) for i,w in enumerate(weights))
            configs.append(row)
    return configs


def polynomial(sites,rev):
    poly={0:1}
    total=1
    for site in order(sites,rev):
        u=Counter()
        total*=sum(t for _,t in site)
        for i,m in poly.items():
            for x,z in order(site,rev):
                u[i+x]+=m*z
        poly=u
    assert sum(poly.values())==total
    return tuple(sorted(poly.items())), total


@lru_cache(maxsize=15000)
def optimum(spec,cut):
    g=gcd(*(s for s,_ in spec))
    assert g>0 and cut%g==0
    if g>1:
        return optimum(tuple((h//g,m) for h,m in spec),cut//g)
    return interval(spec,cut,68)


def evaluate(spec,cut,Q,m,N,L,H):
    """Return an analytic tie only after comparing the entire spectrum."""
    z,lo,hi=target(Q,F(m,N))
    if z:
        if sum((s-cut)*n for s,n in spec)>=0:
            assert L==H==F(N,m)
            return "endpoint"
        if H<F(N,m):
            return "strict"
        return "wrong" if L>F(N,m) else "open"
    if ln(H)[1]<lo:
        return "strict"
    if ln(L)[0]>hi:
        return "wrong"
    j=power(Q,N,m)
    if j>0 and len(spec)==j+1:
        if all(s==cut*i and w==m*comb(j,i)*(Q-1)**i
               for i,(s,w) in enumerate(reversed(spec))):
            assert L<=exponent(Q,j)<=H
            return "face"
    return "open"


def compare_fixed(position,cut,spec,N,m,Q,a,b,closed):
    high,low=spec[-1][0],spec[0][0]
    u=a**(cut-low)*b**(high-cut)
    w=[z*a**(s-low)*b**(high-s) for s,z in spec]
    W=sum(w[position+1-closed:])
    Z=sum(w)
    assert W>=m*u and Z>=W
    if N==m:
        assert Z==W
        return "full"
    P,R=Q.numerator,Q.denominator
    t=W*R+(P-R)*m*u
    l,h=bounds(Z,W)
    x,y=bounds(t,W*R)
    j,k=bounds(N,m)
    q,r=ln(Q)
    if h*r<j*x:
        return "strict"
    if l*q>k*y:
        return "wrong"
    d=power(Q,N,m)
    if d>0 and Z*(W*R)**d==W*t**d:
        return "tie"
    return "open"

def measure(Q,n,uniform,rev=False):
    Q=F(Q)
    choices=palette(Q,uniform)
    decks=list(combinations_with_replacement(choices,n))
    assert len(decks)==comb(n+len(choices)-1,n)
    counts=Counter()
    E=[[F(0),F(0),0] for _ in range(n+1)]
    if uniform:
        assert Q==int(Q)
        E[0]=[F(1),F(1),int(Q)**n]
    for sites in order(decks,rev):
        spec,N=polynomial(sites,rev)
        if len(spec)==1:
            assert uniform
            continue
        counts["lists"]+=1
        for pos in order(range(len(spec)-1),rev):
            cut,tie=spec[pos]
            m=sum(a for _,a in spec[pos+1:])
            assert cut<0 and 0<m<N
            counts["cuts"]+=1
            L,H=optimum(spec,cut)
            kind=evaluate(spec,cut,Q,m,N,L,H)
            counts[kind]+=1
            counts["noninteger"]+=int(power(Q,N,m)<0)
            counts["interior"]+=int(not target(Q,F(m,N))[0])
            if uniform:
                d=next(i for i in range(1,n+1) if m>=int(Q)**(n-i))
                l,u,k=E[d]
                E[d]=[max(l,L),max(u,H),m if L>l or (L==l and m<k) else k]
                if kind=="face":
                    active=[site for site in sites if min(s for s,_ in site)<0]
                    assert len(active)==d
                    assert all(sum(t for s,t in site if s==0)==1 and
                               all(s in (cut,0) for s,_ in site) for site in active)
            for a,b in order(((5,4),(2,1)),rev):
                for closed in order((0,1),rev):
                    cls=compare_fixed(pos,cut,spec,N,m+closed*tie,Q,a,b,closed)
                    counts["fixed_"+cls]+=1
    assert counts["lists"]==len(decks)-int(uniform)
    keys=("endpoint","face","strict","wrong","open")
    names=("fixed_full","fixed_tie","fixed_strict","fixed_wrong","fixed_open")
    assert sum(counts[k] for k in keys)==counts["cuts"]
    assert sum(counts[k] for k in names)==4*counts["cuts"]
    row=dict(q=Q.numerator,base=Q.denominator,kind="uniform" if uniform else "unequal",n=n)
    for k in ("lists","cuts","noninteger","interior")+keys+names:
        row[k]=counts[k]
    faces=[]
    if uniform:
        for j,(l,u,m) in enumerate(E):
            v=exponent(Q,j)
            assert l<=v<=u and (j==0 or l>E[j-1][1])
            r=dict(q=int(Q),n=n,j=j,minimum=int(Q)**(n-j),size=m,
                   numerator=v.numerator,denominator=v.denominator)
            band(r,"best",l,u)
            faces.append(r)
    return row,faces


def gap(Q,r,h,v,s):
    """Bounds with positive common scales. Split weight s is after tilting."""
    Q,r,h,v,s=map(F,(Q,r,h,v,s))
    T=Q-1
    u=(r-h)/(h*(1-r))
    c=h*u
    x,y=v*h/s,v*(1-h)/(1-s)
    assert 0<h<r<1 and c<T and 0<x<=1 and 0<y<=1
    assert v*h<=s<=r-(r-h)*v
    l,L=ln(Q)
    z,Z=ln(1+c)
    d,D=ln(1+u)
    a,A=ln(1+T*v)
    b,B=ln(1+T*x)
    e,E=ln(1+T*y)
    f,G=ln(1+c*v)
    i,I=ln(1+u*x)
    kl=a-s*B-(1-s)*E
    ku=A-s*b-(1-s)*e
    assert ku>=0
    low=z*a-s*D*B-L*G+s*l*i
    high=Z*A-s*d*b-l*f+s*L*I
    assert high>=low and l>Z
    lower=low+(l-Z)*max(0,kl)
    upper=high+(L-z)*ku
    assert upper>=lower
    deriv=None
    if h<s and u<T:
        M=(s+T*v*h)/(1+T*v)
        R=(s-v*h)/(1-v)
        assert h<M<=s<R<=r
        c0=(R-h)/(1-R)
        assert c0<=c<h*T
        av=(1+T)*v/(1+T*v)
        ax=(1+T)*x/(1+T*x)
        assert M==R-av*(R-h) and ax==av*h/M
        assert (s+v*c0)/(1+v*c0)==R
        # Two distinct forms of the derivative used to reduce to c0.
        direct=av/(1+c)-s*ax/(h+c)-v/(1+v*c)+s*v/(s+v*c)
        first=(1-v)*(T-c)/((1+v*T)*(1+c)*(1+v*c))
        second=s*(s-v*h)*(T*h-c)/((s+T*v*h)*(h+c)*(s+v*c))
        assert direct==v*(first-second)>0
        # Lower bound on G at the actual split, not just its derivative.
        assert (1-s)*ln(F((1-s),(1-M)))[0]+s*ln(F(s,M))[0]<=ku
        g=kl+av*z-s*ax*D-G+s*i
        assert g>0
        # Both affine endpoints, independently expressed.
        z0=ln((1-h)/(1-R))
        d0=ln(R/h)
        a0=ln(R/M)
        b0=ln((1-R)/(1-M))
        for w in (M,R):
            val=w*a0[0]+(1-w)*b0[0]+av*z0[0]-w*av*h*(d0[1]+z0[1])/M
            assert val>0
        deriv=g
    return low,high,lower,upper,deriv


def classify(l,h):
    return "positive" if l>0 else "negative" if h<0 else "open"


def split(Q,rev):
    Q=F(Q)
    counts=Counter()
    options=[]
    for j in order(range(1,5),rev):
        r=(1-1/Q)*j/4
        for i in order(range(1,16),rev):
            h=r*i/16
            for t in order(range(1,16),rev):
                v=F(t,16)
                for k in order(range(9),rev):
                    s=v*h+(1-v)*r*k/8
                    l,u,a,b,g=gap(Q,r,h,v,s)
                    counts["cases"]+=1
                    counts[classify(l,u)]+=1
                    counts["full_"+classify(a,b)]+=1
                    counts["derivative"]+=int(g is not None)
                    options.append((l,u,j,i,t,k))
    assert counts["cases"]==4*15*15*9
    ans=dict(q=Q.numerator,base=Q.denominator)
    for k in ("cases","positive","negative","open","full_positive","full_negative",
              "full_open","derivative"):
        ans[k]=counts[k]
    l,u,j,i,t,k=min(options,key=lambda row:(row[0],row[2:]))
    ans.update(j=j,i=i,t=t,k=k)
    ans["min_billion"]=int(l*10**9//(UNIT**2))
    ans["min_hi_billion"]=int(-(-min(a[1] for a in options)*10**9//(UNIT**2)))
    return ans


def lost(Q):
    h=F(1,2)
    v=F(3,10)
    r=F(501,1000)
    l,u,a,b,g=gap(Q,r,h,v,r-(r-h)*v)
    assert a>0 and g is not None
    assert (l>0 if Q==33 else u<0)
    row=dict(q=Q)
    for k,x,y in (("reduced",l,u),("kept",a,b)):
        row[k+"_lo"]=int(x*10**15//(UNIT**2))
        row[k+"_hi"]=int(-(-y*10**15//(UNIT**2)))
    return row

def negative():
    rows=[]
    # Bias check: taking Q=2 instead of Q=16 gives the wrong answer.
    L,H=interval(((-2,225),(-1,30),(0,1)),-1,68)
    assert L<=60<=H and L>exponent(2,8)
    # Use the simplex code from the 15 nonzero linear forms of four bits.
    # Each column is fair, only the zero row has weight zero.
    a=[[((i&j).bit_count()&1) for j in range(1,16)] for i in range(16)]
    assert all(sum(row[j] for row in a)==8 for j in range(15))
    assert [sum(row) for row in a]==[0]+[8]*15
    x,y=interval(((-8,15),(0,1)),-8,68)
    assert x==y==16>exponent(2,4)
    for name,k,d,lo,hi in (("bias",2,8,L,H),("dependent",15,4,x,y)):
        row=dict(kind=name,k=k,dimension=d,assumed=2)
        band(row,"actual",lo,hi)
        band(row,"false",exponent(2,d),exponent(2,d))
        rows.append(row)
    return rows


def main(rev,write):
    start=time.monotonic()
    def elapsed():
        result=time.monotonic()-start
        assert result<14400
        return round(result,3)

    def grids():
        scores=[]
        counts=[]
        for uniform in order((True,False),rev):
            for Q in order((3,4,*LARGE) if uniform else MIX,rev):
                N=7 if uniform and Q==3 else 5
                for n in order(range(2,N+1),rev):
                    row,ev=measure(Q,n,uniform,rev)
                    scores.append(row)
                    counts.extend(ev)
                print("grid",Q,uniform,elapsed(),flush=True)
        report("scale",scores,("kind","q","base","n"),write)
        report("scale_faces",counts,("q","n","j"),write)
        for label in ("uniform","unequal"):
            print(label,{k:sum(r[k] for r in scores if r["kind"]==label)
                         for k in scores[0] if k not in ("kind","q","base","n")})
        assert all(z[k]==0 for z in scores for k in ("wrong","open","fixed_open","fixed_wrong"))

    def scalar():
        results=[]
        for Q in order(QGRID,rev):
            results.append(split(Q,rev))
            print("split",Q,results[-1]["negative"],elapsed(),flush=True)
        report("scale_split",results,("q","base"),write)
        report("scale_slack",[lost(Q) for Q in order((33,34),rev)],("q",),write)
        report("scale_negative",negative(),("kind",),write)
        print("split totals",{k:sum(r[k] for r in results) for k in
              ("cases","full_positive","full_open","full_negative","negative","open","derivative")})
        assert all(r["full_positive"]==r["cases"] and r["open"]==0 for r in results)
    for c in order((scalar,grids),rev):
        c()
    print("seconds",elapsed())


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reverse",action="store_true")
    parser.add_argument("--write",action="store_true")
    args=parser.parse_args()
    main(args.reverse,args.write)
