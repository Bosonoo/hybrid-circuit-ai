"""MARKWIRE. Backward local recovery with continuous scaled arithmetic.

Positive whole numbers in code routines describe private binary flags. All
dependence of the execution on measured averages uses affine, min and max
operations. Exact arithmetic below is for testing. The protocol is anonymous.
"""
from fractions import Fraction as F


def width(t,m):
    assert t>=1 and m>=1
    q=1+(1<<(t-1))
    a,b=0,q
    while b-a>1:
        c=(a+b)//2
        if c**m>=q:b=c
        else:a=c
    assert a**m<q<=b**m
    return a


def code(w,t):
    # Low bit is opening. Then t-1 trade flags beginning with the earliest.
    marks=w>>1
    assert 0<=marks<1<<(t-1)
    if w&1:
        if marks==0:return 1<<(t-1)
        marks=marks&(marks-1)
    return marks


def digits(q,m,L):
    assert 0<=q<(L+1)**m
    out=[]
    for _ in range(m):
        q,r=divmod(q,L+1)
        out.append(r)
    assert q==0
    return tuple(out)


def prior(v,j):
    # v is a symbol for j observed trades. The return is meaningful only
    # for the chosen representative. j=1 is the last backward step.
    assert 0<=v<=1<<j
    if v==1<<j:
        return 0,1<<(j-1)
    mark,u=divmod(v,1<<(j-1))
    return mark,u


def codewords(w,t,m):
    """One true local word -> m digits if marked, None otherwise."""
    if not (w>>t)&1:
        return None
    L=width(t,m)
    return digits(code(w% (1<<t),t),m,L)


def clipped(z,x):
    return min(x,max(z,0))


def greedy(value,x,rho,t):
    """Decode ONE scaled symbol with t bits, high bit the special label."""
    assert 0<=rho<F(1,2)
    digits=[]
    for power in range(t-1,-1,-1):
        bit=clipped((value-((1<<power)-1+rho)*x)/(1-2*rho),x)
        digits.append(bit)
        value-=bit*(1<<power)
    return digits[::-1]


def dot(bits):
    return sum(v*(1<<j) for j,v in enumerate(bits))


def from_sums(w,t,history,x,rho):
    """One noisy scalar per exchange. Recover one terminal sign ±x.

    history[j-1] is the observed mean at event j centered and multiplied
    by the known amplitude denominator. No unscaled decoded bits.
    """
    assert len(history)==len(rho)==t
    v=code(w,t+1)
    flags=[x*((v>>k)&1) for k in range(t+1)]
    for j in range(t,0,-1):
        mark=flags[j-1]
        own=flags[:j-1]+[flags[-1]]
        other=greedy(history[j-1]-dot(own),x,rho[j-1],j)
        flags=[min(x-mark,u)+min(mark,v) for u,v in zip(own,other,strict=True)]
    return 2*flags[0]-x


def from_vectors(w,t,history,x,rho):
    """General receiver. Finite one-hot gate table, scaled by x."""
    initial=code(w,t+1)
    prob=[x*int(k==initial) for k in range((1<<t)+1)]
    for j in range(t,0,-1):
        y=history[j-1]
        h=rho[j-1]
        assert 0<=h<F(1,2)
        m=len(y)
        L=width(j,m)
        choices=[digits(k,m,L) for k in range((1<<(j-1))+1)]
        # Recover x-scaled sum indicators at each channel independently.
        sums=[[clipped((x/2-abs(z-r*x))/(F(1,2)-h),x)
               for r in range(2*L+1)] for z in y]
        q=[0]*len(choices)
        for v,mass in enumerate(prob):
            mark,u=prior(v,j)
            if not mark:     # static wiring for the jth layer, independent of data
                q[u]+=mass
            else:
                for a,d in enumerate(choices):
                    accept=min(sums[z][b+c] for z,(b,c) in enumerate(zip(choices[u],d,strict=True)))
                    q[a]+=min(mass,accept)
        prob=q
    return prob[1]-prob[0]


def safe(t,m,setting):
    L=width(t,m)
    den=dict(exact=2*L,zero=6*L+1,half=4*L+1)
    return F(1,den[setting])


def listen(w,k,m,setting,fault,scale=F(15,16)):
    """Form all means and apply signed errors in units of the local ceiling.

    The initial scale is exact only for 'exact'. All other observations are
    perturbed, including those at earlier events.
    """
    n=len(w)
    x=F(1,n)
    y0=sum(F(a&1,n) for a in w)
    assert x==y0
    X=y0 if setting=="exact" else y0+fault(0,0)*x*scale*safe(k,m,setting)
    base=F(1,2) if setting=="half" else F(0)
    signals=[]
    bounds=[]
    for j in range(1,k+1):
        L=width(j,m)
        r=[codewords(a,j,m) for a in w]
        assert sum(v is not None for v in r)==2
        # One bound per event. Never use a measured noise sign in decoding.
        e=scale*safe(j,m,setting)
        obs=[]
        for g in range(m):
            b=sum(base if v is None else F(v[g],L) for v in r)*x
            noise=fault(j,g)
            assert abs(noise)<=1
            obs.append(L*(b+x*e*noise-base)+2*L*base*X)
        signals.append(obs)
        # Roundoff-free common bound. The known schedule and chosen
        # radii, never the observed n or x, determine this quantity.
        init=0 if setting=="exact" else scale*safe(k,m,setting)
        rho=L*(e+(1 if setting=="half" else 2)*init)/(1-init)
        assert rho<F(1,2)
        bounds.append(rho)
    return X,signals,bounds
