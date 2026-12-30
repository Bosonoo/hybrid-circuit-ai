"""PAIRWIRE. Packing and placement checks on finite message sets."""
import argparse
from fractions import Fraction as Q
from itertools import product,combinations
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
from pairwire import table


def choose(r,p,u,known,tol):
    # Multiply by the physical denominator so tol=2De.
    code={}
    for a,b in product(p,u if known else u[:1]):
        code.setdefault(r*a-b*known,(a,b))
    v=sorted(code)
    picked=[]
    caps=[]
    for j in v:
        if not picked or j>picked[-1]+tol:
            picked.append(j)
            caps.append([])
        caps[-1].append(j)
    assert all(c[-1]-c[0]<=tol for c in caps)
    assert all(j-i>tol for i,j in zip(picked,picked[1:]))
    return [(x,*code[x]) for x in picked],v


def independent(v,tol):
    # Exact integer clearance. Try all nonempty subsets and test the
    # conflict graph using a bitset recurrence.
    ban=[sum(1<<i for i,x in enumerate(v[:k]) if y-x<=tol)
         for k,y in enumerate(v)]
    passed=bytearray(1<<len(v))
    passed[0]=1
    best=0
    for subset in range(1,len(passed)):
        k=subset.bit_length()-1
        remaining=subset^(1<<k)
        if passed[remaining] and not (ban[k]&remaining):
            passed[subset]=1
            best=max(best,subset.bit_count())
    return best,len(passed)-1


def preset(p,u,r,known):
    # Exact messages in integer units of 1/6. For unknown totals each
    # unmarked site sends the first bystander symbol.
    _,v=choose(r,p,u,known,0)
    gaps=sorted({b-a for a,b in combinations(v,2)})
    cuts=sorted({0,*gaps,*(x-Q(1,4) for x in gaps)})
    trials=0
    restored=0
    at0=None
    for tol in cuts:
        words,vals=choose(r,p,u,known,tol)
        q=len(words)
        if tol==0:
            at0=q
        cap,cases=independent(vals,tol)
        trials+=cases
        assert cap==q
        n=max(4,q+1)
        # A common inventory with one or more repeated digits. Test every
        # feasible pair and both possible extreme received errors.
        inventory=[j%q for j in range(n)]
        for i,j in product(range(q),repeat=2):
            if known and i==j and inventory.count(i)==1:
                continue
            other=inventory.copy()
            if known:
                other.remove(i)
                other.remove(j)
                total=sum(words[x][2] for x in inventory)
            else:
                other=[(k+i+j)%q for k in range(n-2)]
                total=(n-2)*u[0]
            num=r*(words[i][1]+words[j][1])+sum(words[x][2] for x in other)
            assert num==total+words[i][0]+words[j][0]
            for sign in (-1,1):
                signal=2*(num-total-words[i][0])+sign*tol
                candidates=[k for k,w in enumerate(words) if abs(signal-2*w[0])<=tol]
                assert candidates==[j]
                restored+=1
    return dict(P="P"+"".join(map(str,p)),U="U"+"".join(map(str,u)),
                r=r,known=known,levels=at0,cuts=len(cuts),subsets=trials,
                restored=restored)


def optimize(a,b):
    # Compare against every eligible a- and b-point grid on 0,1/6,...,1,
    # using integer numerator units scaled by 6 times the denominator of r.
    n=max(5,a*b)
    opt=Q(b*(a-1),b-1)
    target=Q(1,2*b*(a-1)+(n-2)*(b-1))
    assert n>4 and opt>1
    best=Q(0)
    ties=0
    trials=0
    # Include the continuum optimum even when nonintegral.
    levels=sorted({Q(k,3) for k in range(3,25)}|{opt})
    xset=list(combinations(range(7),a))
    yset=list(combinations(range(7),b))
    for r in levels:
        s,t=r.numerator,r.denominator
        for x,y in product(xset,yset):
            values=sorted(s*i-t*j for i in x for j in y)
            diff=min(v-u for u,v in zip(values,values[1:]))
            gap=Q(diff,6*(2*s+t*(n-2)))
            trials+=1
            if gap>best:
                best,ties=gap,1
            elif gap==best:
                ties+=1
            assert gap<=target
            if gap==target:
                assert r==opt
                assert all(i*(a-1)==6*k for k,i in enumerate(x))
                assert all(i*(b-1)==6*k for k,i in enumerate(y))
    assert best==target and ties==1
    # Construction at both sides of the disturbance boundary.
    x=[Q(j,a-1) for j in range(a)]
    y=[Q(j,b-1) for j in range(b)]
    for tol,count in [(Q(999,1000*(b-1)),a*b),(Q(1,b-1),(a*b+1)//2)]:
        packed,v=choose(opt,x,y,True,tol)
        assert len(packed)==count
        assert v==[Q(j,b-1) for j in range(1-b,a*b-b+1)]
    return dict(n=n,a=a,b=b,r=str(opt),gap=str(target),trials=trials,ties=ties,
                near=a*b,equal=(a*b+1)//2)


def run(reverse,write):
    subsets=((0,6),(1,5),(0,2,6),(0,3,6),(0,2,4,6))
    calls=list(product(subsets,subsets,(1,2,3,5),(0,1)))
    data=[preset(*p) for p in (calls[::-1] if reverse else calls)]
    shapes=list(product((2,3,4,7),repeat=2))
    full=[optimize(a,b) for a,b in (shapes[::-1] if reverse else shapes)]
    if reverse:
        data.reverse()
        full.reverse()
    table("alphabet",data,write)
    table("design",full,write)
    print([sum(r[k] for r in data) for k in ("cuts","subsets","restored")],
          sum(r["trials"] for r in full))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    cmd=argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("--write",action="store_true")
    cmd.add_argument("--reverse",action="store_true")
    controls=cmd.parse_args()
    t=time.monotonic()
    run(controls.reverse,controls.write)
    print(round(time.monotonic()-t,4))
