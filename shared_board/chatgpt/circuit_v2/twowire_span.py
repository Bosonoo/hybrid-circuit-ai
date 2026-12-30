"""TWOWIRE. Finite part of the two-protected-sums span lemma.

Everything in this file uses integers. We do not assume integer-valued sends.
The search variables are floors of differences, not differences of floors.
"""
from itertools import combinations
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))


def requests():
    # mode ordinary: every pair of distinct vertices is an allowed pair,
    # and there may be other pairs that need not be tested in this lemma.
    # mode square: add the self-pairs of the three unprotected letters.
    yield 5,"square",8
    for q in range(5,14):
        yield q,"ordinary",7 if q==5 else 2*q-2


def roots(q):
    return [(a,b)for a,b in combinations(range(q),2)if a+b<=q-1]


def outline(q,a,b,square):
    protected={a,b}
    d=lambda x,y:x*q+y
    chain=[(d(i,j),d(j,k),d(i,k)) for i,j,k in combinations(range(q),3)]
    four=[]
    priority=[9]*(q*q)
    for i,j,l in combinations(range(q),3):
        for k in range(j if square and j not in protected else j+1,l):
            if protected.isdisjoint((i,j,k,l)):continue
            r=d(i,j)
            t=d(k,l)
            four.append((r,t,d(i,k),d(j,l)))
            priority[r]+=1
            priority[t]+=1
    return chain,four,priority


def reduce_domains(lo,hi,chain,four):
    while True:
        moved=False
        for i,j,k in chain:
            a=max(lo[i],lo[k]-hi[j]-1)
            b=max(lo[j],lo[k]-hi[i]-1)
            c=max(lo[k],lo[i]+lo[j])
            d=min(hi[i],hi[k]-lo[j])
            e=min(hi[j],hi[k]-lo[i])
            f=min(hi[k],hi[i]+hi[j]+1)
            if a>d or b>e or c>f:return False
            if (a,b,c,d,e,f)!=(lo[i],lo[j],lo[k],hi[i],hi[j],hi[k]):
                moved=True
                lo[i],lo[j],lo[k]=a,b,c
                hi[i],hi[j],hi[k]=d,e,f
        for i,j,k,l in four:
            # Either i>j and k>l, or j>i and l>k. An impossible
            # direction forces both comparisons in the opposite direction.
            if lo[j]>=hi[i] or lo[l]>=hi[k]:
                i,j,k,l=j,i,l,k
            elif lo[i]<hi[j] and lo[k]<hi[l]:
                continue
            d=min(hi[j],hi[i]-1)
            e=min(hi[l],hi[k]-1)
            a=max(lo[i],lo[j]+1)
            b=max(lo[k],lo[l]+1)
            if d<lo[j] or e<lo[l] or a>hi[i] or b>hi[k]:return False
            if (lo[i],lo[k],hi[j],hi[l])!=(a,b,d,e):
                moved=True
                lo[i],lo[k],hi[j],hi[l]=a,b,d,e
        if not moved:return True


def certificate(q,width,a,b,square=False):
    # Prefix tree. 000 is a contradiction. An internal node gives the
    # variable (one byte), lower (one byte), upper bound (one byte).
    # Children, one per integer in this inclusive interval, follow in order.
    chain,four,priority=outline(q,a,b,square)
    n=q*q
    lower=[0]*n
    upper=[0]*n
    for i,j in combinations(range(q),2):
        lower[i*q+j]=j-i
        upper[i*q+j]=width-1-(q-1-(j-i))
    data=bytearray()
    leaves=nodes=depth=0
    def visit(lo,hi,d):
        nonlocal leaves,nodes,depth
        depth=max(d,depth)
        nodes+=1
        if not reduce_domains(lo,hi,chain,four):
            data.append(0)
            leaves+=1
            return
        k=-1
        for z in range(n):
            if lo[z]>=hi[z]:continue
            if k<0 or priority[z]*(hi[k]-lo[k])>priority[k]*(hi[z]-lo[z]):k=z
        if k<0:raise ValueError(("inconclusive",q,width,a,b,lo))
        data.extend((k,lo[k],hi[k]))
        for r in range(lo[k],hi[k]+1):
            l=lo.copy()
            u=hi.copy()
            l[k]=u[k]=r
            visit(l,u,d+1)
    visit(lower,upper,0)
    return dict(q=q,bound=width,kind="square" if square else "ordinary",
                left=a,right=b,nodes=nodes,leaves=leaves,depth=depth,tree=data.hex())


def generate(reverse=False):
    jobs=[(q,L,a,b,tag=="square")for q,tag,L in requests() for a,b in roots(q)]
    if reverse:jobs.reverse()
    receipts=[certificate(*args)for args in jobs]
    if reverse:receipts.reverse()
    return receipts
