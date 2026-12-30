"""PAIRWIRE. Independent column checks for the intermediate length results."""
import argparse
from fractions import Fraction as Q
from itertools import product,permutations
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
from pairwire import table
from pairwire_length import gap,setup

ONE=Q(1)


def reductions(n,r):
    """Test a useful column (an original holder at p versus at z).

    The ordinary outside sites have identical values, the original
    holders have extreme signals. The weights of z, i and p vary.
    """
    j,g=setup(n,r)
    c=r-1
    points=(Q(0),Q(1,500),Q(1,4),ONE)
    marked=[(r-u*c,1-v)for u,v in product(points,repeat=2)]
    trials=separating=saturated=0
    for (t,w),(x,v),z,d,m in product(marked,marked,points,(0,1),points):
        y=1+c*z
        u=(4*z+d)*c
        h=n-3+u
        assert h>=n-3+4*(y-1)
        a=(h*m+t*w)/(h+t+r+y)
        b=(h*m+t*w+r+x*v)/(h+t+r+x)
        trials+=1
        if b-a>j:
            separating+=1
            assert u<2*c and y<1+c/2
            assert x>r-7*c/100 and x-y>43*c/100
            assert h*m<Q(n,2)-4
            lo=t*w/(n-3+t+r+1)
            hi=(t*w+r+x*v)/(n-3+t+r+x)
            assert hi-lo>=b-a
            yes=gap(n,r,r-t*w,r-x*v)
            assert g>=yes>=hi-lo
            saturated+=int(yes==g)
    assert separating>0 and saturated>0
    return dict(n=n,r=str(r),columns=trials,used=separating,upper=saturated)


def data(r,cases,mix):
    # Six occupied positions. A common, equal background supplies
    # all other sites. Do not assume it is either zero or one.
    c=r-1
    for k in range(6):
        tiny=Q(k,10**7) if mix else Q(0)
        if cases==0:
            yield ONE,Q(0),r,1-tiny
        elif cases==1:
            yield ONE,Q(0),r-tiny*c,ONE
        elif cases==2:
            yield r-tiny*c,Q(0),ONE,ONE
        elif cases==3:
            yield 1+c/2+tiny*c,ONE/3,1+c/3,ONE/2
        elif cases==4:
            yield ONE,Q(1),r,1-tiny
        elif cases==5:
            yield r,Q(1),r,ONE
        elif cases==6:
            yield ONE,Q(1),ONE,Q(0)
        else:
            yield r,Q(0),r,ONE


def classify(group,n,r,bg,delta):
    c=r-1
    outside=(n-len(group))*bg[0]
    weight=outside+sum(w for w,_,_,_ in group)
    total=outside*bg[1]+sum(w*v for w,v,_,_ in group)
    m=total/weight
    eta=delta*r*c/(100*n)
    live={}
    for idx,(w,v,t,u) in enumerate(group):
        if (8*(w-1)>weight-n or 32*w*v>total
                or 32*w*(1-v)>weight-total):
            continue
        a=r*(1-m)-t*(u-m)
        b=r*m+w*(v-m)
        assert 0<=a<=r and 0<=b<=r
        s=a+b
        orient=s>r
        z=2*r-s if orient else s
        p=r-b if orient else b
        if z:
            label=min(99,int(100*p/z))
        else:
            label=0
        e=eta
        k=0
        while e<z:
            e*=Q(101,100)
            k+=1
        live.setdefault((orient,k,label),[]).append((idx,s,b))
    return list(live.values()),weight,m,eta


def endpoint(n,r,group,bg,live,w,m,eta):
    j,_=setup(n,r)
    for (_,x,y),(_,u,v) in permutations(live,2):
        for a,b,c,d in ((x,y,u,v),(2*r-x,r-y,2*r-u,r-v)):
            assert abs(a-c)<=a/100+eta
            assert abs(b-d)<=a/50+eta
    outside=(n-len(group))*bg[0]
    lows=[None,None]
    highs=[None,None]
    jobs=0
    ids={i:(s,b)for i,s,b in live}
    for a in range(2):
        for sites in permutations(ids,2+a):
            h=sites[0]
            for weight,value in ((ONE,Q(0)),(r,Q(0)),(ONE,ONE),(r,ONE)):
                num=outside*bg[1]+weight*value
                den=outside+weight
                for i,(e0,e1,m0,m1) in enumerate(group):
                    if i!=h:
                        q,v=(m0,m1) if i in sites else (e0,e1)
                        num+=q*v
                        den+=q
                mean=num/den
                other=sum(ids[i][0] for i in sites[1:])
                holder=r*(1-m)-weight*(value-m)
                centered=(2+a)*r-holder-ids[h][1]-other
                assert (mean-m)*den==centered
                assert 97*w<=100*den<=103*w
                lows[a]=mean if lows[a]is None else min(lows[a],mean)
                highs[a]=mean if highs[a]is None else max(highs[a],mean)
                jobs+=1
    for a,b in zip(highs,lows):
        assert a-b<=Q(134,100)*r/n
    diff=max(highs)-min(lows)
    assert diff<=j+5*eta/w
    return jobs,int(diff==j),int(diff>j)


def multicase(n,r):
    groups=worlds=tight=extra=0
    for cases,(bw,bv),mix,delta in product(range(8),
            [(ONE,Q(0)),(ONE,Q(1)),(ONE,Q(1,2)),(r,Q(0)),(r,Q(1)),(r,Q(3,4))],
            (0,1),(ONE,Q(1,10**8))):
        g=list(data(r,cases,mix))
        bg=(bw,bv)
        parts,w,m,eta=classify(g,n,r,bg,delta)
        for layer in parts:
            if len(layer)>=3:
                k,u,v=endpoint(n,r,g,bg,layer,w,m,eta)
                groups+=1
                worlds+=k
                tight+=u
                extra+=v
    assert tight>0
    return dict(n=n,r=str(r),groups=groups,worlds=worlds,at_J=tight,beyond_J=extra)


def main(write,reverse):
    tasks=[(128,Q(17,16)),(200,Q(2)),(256,Q(2)),(400,Q(4)),
           (512,Q(4)),(10000,Q(100)),(10**9,Q(2))]
    for name,fn in [("reduction",reductions),("groups",multicase)]:
        rows=[fn(*x)for x in (tasks[::-1] if reverse else tasks)]
        if reverse:
            rows.reverse()
        table("precision_"+name,rows,write)
        print({k:sum(r[k]for r in rows)for k in list(rows[0])[2:]})


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write",action="store_true")
    parser.add_argument("--reverse",action="store_true")
    flags=parser.parse_args()
    start=time.monotonic()
    main(flags.write,flags.reverse)
    print(round(time.monotonic()-start,4))
