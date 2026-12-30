"""MARKWIRE. Scalar code attaining the variable-idle converse at every horizon."""
from fractions import Fraction as F
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import markwire as m


def send(w,j,last):
    """No measured argument. Only local flags and the known schedule."""
    p=w%(1<<j)
    if last:
        p,L=m.code(p,j),1<<(j-1)
    else:
        L=(1<<j)-1
    return F(p if w>>j&1 else L-p,L)


def transcript(words,k,errors):
    n=len(words)
    assert sum(v&1 for v in words)==1
    assert len(errors)==k
    limit=F(1,1<<(k-1))
    observed=[]
    for j,e in enumerate(errors,1):
        assert abs(e)<limit
        assert sum((v>>j)&1 for v in words)==2
        observed.append((sum(send(v,j,j==k) for v in words)+e)/n)
    return observed


def center(y,x,P,total):
    # total is x times the sum of codes across all sites.
    return (P*(y-1)+2*P*x+total)/2


def decode(readings,x,limit):
    """Reconstruct sums for the reduced code using *only* x and common readings.

    Every data-dependent operation is affine, min or max. x is a measurement.
    The bit indices and multiplier tables depend only on the public clock.
    """
    k=len(readings)
    assert 0<=limit<F(1,1<<(k-1))
    # first[d-1] is x if the opening site was first marked at event d.
    first=[]
    unseen=x
    history=[]
    for j,y in enumerate(readings[:-1],1):
        N=1<<(j-1)
        P=2*N-1
        total=x*(1+4*(N-1))
        z=center(y,x,P,total)
        digits=m.greedy(z,x,P*limit/2,j+1)
        marked=digits[0]
        new=min(unseen,marked)
        rehit=sum(min(v,marked)*(1<<d) for d,v in enumerate(first))
        # Recover the reduced sums for the previous trade. Replacing the
        # first opener contact removes precisely its contribution to marks.
        history.append(m.dot(digits[1:])+N*new-rehit)
        first.append(new)
        unseen-=new
    N=1<<(k-1)
    total=2*(N-1)*x+N*unseen-m.dot(first)
    history.append(center(readings[-1],x,N,total))
    # Earlier sums were already decoded exactly. A zero upper bound works.
    return history,[F(0)]*(k-1)+[N*limit/2]


def score(w,j,history,x,rhos):
    return m.from_sums(w%(1<<(j+1)),j,history[:j],x,rhos[:j])


def runprefix(w,k,limit,errors):
    """Validation. Keep labels, error signs and true population out of decode."""
    assert all(abs(z)<=limit for z in errors)
    x=F(sum(v&1 for v in w),len(w))
    y=transcript(w,k,errors)
    a,rhos=decode(y,x,limit)
    previous=[]
    for j in range(1,k+1):
        h=sum(m.code(v%(1<<j),j) for v in w if v>>j&1)
        assert abs(a[j-1]-h*x)<=rhos[j-1]*x
        previous.append(tuple(score(v,j,a,x,rhos) for v in w))
    return previous
