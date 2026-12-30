"""SECONDWIRE. Independent priority checks with bit columns, covering dense calendars."""
import argparse
from collections import Counter
from math import comb,perm
from fractions import Fraction as F
from pathlib import Path
from time import monotonic
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from pairwire import table
import wakewire_verify as checker
from secondwire import candidate
import shoalwire as edge


def decode(mask):
    return tuple(1+i for i in range(mask.bit_length())if mask>>i&1)


def site(mask,strike):
    if mask==0:return (0,)
    marks=decode(mask)
    if mask==3:return (29,)
    if mask==2:return (30,)
    if mask&2:
        if mask&1==0 and mask.bit_count()>=3:return (40,marks)
        if mask.bit_count()==2 and marks[1]!=strike:return (35,marks)
    if mask.bit_count()==1:
        if marks[0]==(strike or 3):return (25,)
        return (20+(strike>0 and marks[0]==strike+1),marks)
    if strike and len(marks)==2 and marks[-1]==strike and not mask&2:
        return (23,marks)
    return (10,marks)


def assess(seq,b):
    masks=[0]*(max(seq)+1)
    positions=list(range(len(masks)))
    possible=set(positions)
    for i in range(0,len(seq),2):
        x,y=seq[i:i+2]
        positions=[x+y-c if c==x or c==y else c for c in positions]
        masks[x]+=1<<(i//2)
        masks[y]+=1<<(i//2)
        if i==0:continue
        strike=b if 0<b<=i//2+1 else 0
        values=sorted(((site(m,strike),j)for j,m in enumerate(masks)),reverse=True)
        def correct(z):
            if not masks[z]:return True
            # Find the best two other sites. Deletion is at the origin.
            elsewhere=[r for r in values[:3]if r[1]!=z]
            left=(32 if masks[z]==3 else
                  28 if strike and masks[z]==2+(1<<(strike-1)) else -10)
            if positions[z]==z:return left>elsewhere[0][0][0]
            return (elsewhere[0][1]==positions[z] and elsewhere[0][0][0]>left and
                    (len(elsewhere)==1 or elsewhere[0][0]>elsewhere[1][0]))
        possible={z for z in possible if correct(z)}
    return len(possible)


def check(k,reverse):
    thin=Counter()
    total=0
    for v in checker.strings(k):
        total+=1
        d=2*k-1-max(v)
        for b in sorted([0,*range(3,k+1)],reverse=reverse):
            x=assess(v,b)
            if d<2:assert x==2
            else:thin[b]+=x-2
    for b,c in thin.items():
        assert c==-4*(k-2)*(2*k-5)-candidate(k,b)
    assert len(thin)==k-1
    return total


def all_cases(k,reverse):
    calendar=edge.calendars(k)
    scores=Counter()
    special=Counter()
    choices=[0,*range(3,k+1)]
    for pattern in calendar[::(-1 if reverse else 1)]:
        seq=[j for t in range(1,k+1)for j,c in enumerate(pattern)if t in c]
        r=len(pattern)
        multiplicity=edge.orders(k,pattern)
        # Inspect the component containing the second exchange.
        moved=[tuple(3-t if t<=2 else t for t in c) for c in pattern]
        edges,size=edge.component(moved)
        bad=edges>2 or edges==2 and size==2
        if bad and r<2*k-2:special[r]+=multiplicity
        for b in choices:
            successes=assess(seq,b)
            if not bad:assert successes>=2
            scores[b,r]+=multiplicity*successes
    n=3*k*k
    den=(n*(n-1))**k
    probability=F(sum(perm(n,r)*v for r,v in special.items()),den)
    rows=[]
    for b in choices:
        ex=F(sum(perm(n,r)*v for (j,r),v in scores.items() if j==b),den)
        c=-4*(k-2)*(2*k-5)-candidate(k,b)
        mass=edge.marked_probability(n,k,2)
        lo=2+mass*c-2*probability
        hi=2+edge.expected_returns(n,k)-mass*(2*k*(k-1)-c)
        assert lo<=ex<=hi and abs(ex-2-F(c,n*n))<=F(144*k**4,n**3)
        assert probability<=F(64*k**4,n**3)
        rows.append(dict(k=k,low=b,n=n,forms=len(calendar),wins=str(ex),third=c,
                         scaled=str((ex-2)*n*n),bad=str(probability)))
    return rows


def main(args):
    now=monotonic()
    count=sum(check(k,args.reverse)for k in sorted(range(2,8),reverse=args.reverse))
    checked=[r for k in sorted(range(2,7),reverse=args.reverse)for r in all_cases(k,args.reverse)]
    table("second_independent",sorted(checked,key=lambda x:(x["k"],x["low"])),args.write)
    print(count,"thin partitions",sum(x["forms"]for x in checked),"dense checks",
          round(monotonic()-now,3))


if __name__=="__main__":
    if not __debug__:raise RuntimeError("Keep assertions")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write",action="store_true")
    parser.add_argument("--reverse",action="store_true")
    main(parser.parse_args())
