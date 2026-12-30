"""MARKWIRE. Exchanging symbols when at least two sites start away from zero."""
from fractions import Fraction as F
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import markwire as m


def levels(q,t,d):
    assert q>=2 and t>=1 and d>=1
    count=q<<(t-1)
    lo,hi=0,count
    while lo+1<hi:
        u=(hi+lo)//2
        if u**d<count:lo=u
        else:hi=u
    assert lo**d<count<=(lo+1)**d
    return lo


def compete(counts,t,left,right,gap):
    """Produce both histories, including padding. Records 0,1 change status at t."""
    q=1+len(counts)
    assert all(v>=1 for v in counts) and sum(counts)>=2
    assert 0<=left<right<q<<(t-1)
    a,b=left%q,right%q
    # Different symbol records may require the *same* initial symbol
    # twice at named sites. This construction requires those copies.
    assert not (a==b!=0 and counts[a-1]<2)
    background=8
    original=[a,b,0,0,0,0]
    original+=[0]*(background-original.count(0))
    for label,k in enumerate(counts,1):
        original.extend([label]*(k-original.count(label)))
    values=list(original)
    A,B=left//q,right//q
    pivot=(A^B).bit_length()-1
    pairs=[]
    for j in range(t-1):
        u,v=(A>>j)&1,(B>>j)&1
        if u and v:
            x,y=0,1
        elif u or v:
            x=v
            if j==pivot:
                y=next(i for i in range(6,len(values)) if values[i]!=values[1-x])
            else:y=6
        else:x,y=6,7
        values[x],values[y]=values[y],values[x]
        pairs.append((x,y))
    assert values[0]!=values[1]
    twins=[]
    for partner in (0,1):
        story=pairs+[(2,partner)]+[(4,5)]*gap
        words,truth=scenario(original,story,q)
        assert tuple(v%(q<<(t-1)) for v in words[:2])==(left,right)
        twins.append((words[2],truth[-1][2],words[4:]))
    assert twins[0][0]==twins[1][0] and twins[0][1]!=twins[1][1] and twins[0][2]==twins[1][2]
    return twins


def scenario(opens,pairs,q):
    assert set(opens)==set(range(q))
    state=list(opens)
    words=list(opens)
    trace=[tuple(state)]
    for j,(a,b) in enumerate(pairs):
        assert a!=b
        state[a],state[b]=state[b],state[a]
        words[a]+=q<<j
        words[b]+=q<<j
        trace.append(tuple(state))
    return words,trace


def sums(words,q,k,d,idle,x,alpha,pattern):
    """Return scaled center values to the anonymous receiver.

    In the variable-idle scalar branch the population total is determined
    by the opening inventory and the number of events so far.
    """
    n=len(words)
    known_inventory=sum(w%q for w in words)
    y=[]
    rho=[]
    for j in range(1,k+1):
        P=levels(q,j,d)
        N=q<<(j-1)
        row=[]
        assert sum((w//N)%2 for w in words)==2
        for g in range(d):
            note=0
            for w in words:
                code=m.digits(w%N,d,P)[g]
                note+=code if (w//N)%2 else P-code if idle else 0
            eps=1-2*((j+g+pattern)%2)
            if idle:
                assert d==1
                e=eps*alpha/P
                receipt=(F(note,P)+e)/n
                total=known_inventory+2*(N-q)
                b=(P*(receipt-1)+x*(2*P+total))/2
            else:
                e=eps*alpha/(2*P)
                receipt=(F(note,P)+e)/n
                b=P*receipt
            row.append(b)
        y.append(row)
        rho.append(alpha/2)
    return y,rho


def onehot(q,y,rho,x):
    assert 0<=rho<F(1,2) and x>0
    return [m.clipped((x/2-abs(y-r*x))/(F(1,2)-rho),x) for r in range(q)]


def vector(w,q,k,h,x,rhos):
    mass=[x*int(w==i) for i in range(q<<k)]
    for t in range(k,0,-1):
        y=h[t-1]
        d=len(y)
        P=levels(q,t,d)
        N=q<<(t-1)
        accept=[onehot(2*P+1,r,rhos[t-1],x) for r in y]
        labels=[m.digits(z,d,P) for z in range(N)]
        nxt=mass[:N]
        for i,a in enumerate(labels):
            for j,b in enumerate(labels):
                test=min(accept[s][a[s]+b[s]] for s in range(d))
                nxt[j]+=min(mass[N+i],test)
        mass=nxt
    return tuple(mass)


def scalar(w,q,k,h,x,rhos):
    """Current symbol as scaled indicators. Greedy decoding of the mark bits."""
    val=[x*int(i==w%q) for i in range(q)]
    flags=[x*((w//q>>j)&1) for j in range(k)]
    for t in range(k,0,-1):
        rho=rhos[t-1]
        flag=flags.pop()
        z=h[t-1][0]-sum(i*y for i,y in enumerate(val))-q*m.dot(flags)
        picks=[]
        for idx in reversed(range(t-1)):
            W=q<<idx
            bit=m.clipped((z-(W-1+rho)*x)/(1-2*rho),x)
            z-=W*bit
            picks.append(bit)
        def select(a,b):
            return [min(f,x-flag)+min(g,flag) for f,g in zip(a,b,strict=True)]
        val=select(val,onehot(q,z,rho,x))
        flags=select(flags,reversed(picks))
    return tuple(val)
