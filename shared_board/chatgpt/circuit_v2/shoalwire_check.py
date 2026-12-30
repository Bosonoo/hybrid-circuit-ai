"""SHOALWIRE. Nonasymptotic checks, shared-reference tests and flag schedules."""
import argparse
from collections import Counter
from itertools import product
from fractions import Fraction as F
from math import comb
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
from pairwire import table
import shoalwire as s
import wakewire as w
from wakewire_verify import strings,read
from fixwire_rates import values


def witness(k,picks,totals,n):
    actual=s.all_prob(n,k,totals)
    for task,b in picks:
        case=actual[task,b]
        pr=(1-F(2,n))**k+case/n
        if k<=2:
            optimum=1 if k==1 else 1-F(2*(n-2),n*n)
            assert pr<=optimum
            if b==k or k==1:assert pr==optimum
        if k==3 and n>=8:
            _,_,last,early,late=values(n)
            assert pr<=(last if task else early if b==2 else late)
        if n<3*k*k or k==1:continue
        lo,hi,c,prob=s.accounting(n,k,k,b,task)
        assert lo<=case<=hi
        assert actual['bad']<=prob
        assert abs(case-2-F(c,n*n))<=F(144*k**4,n**3)
    return actual


def incidence(reverse):
    summaries=[]
    records=[]
    cells=0
    for k in sorted(range(1,7),reverse=reverse):
        size,picks,totals=s.count(k,reverse)
        cells+=size*len(picks)
        if k<=5:
            parts=Counter(2*k-max(x)-1 for x in strings(k,limit=2*k))
            assert totals['weight']==parts
        n0=3*k*k
        grid=sorted(set([*range(2,2*k+2),n0,n0+1,4*n0,100*n0,n0*n0]),reverse=reverse)
        for n in grid:
            data=witness(k,picks,totals,n)
            if n==n0:
                for last,b in picks:
                    ex=data[last,b]
                    ratio=(ex-2)*n**2
                    tr=w.third(k,b,last)
                    records.append(dict(k=k,n=n,goal='end' if last else 'all',selected=b,
                                        moved=str(ex),scaled=str(ratio),third=tr,error=str(ratio-tr)))
        summaries.append(dict(k=k,types=size,partitions=sum(totals['weight'].values()),
                              pairs=totals['weight'][2],bad=sum(totals['bad'].values()),
                              rules=len(picks),grids=len(grid),decisions=size*len(picks)))
    summaries.sort(key=lambda a:a['k'])
    records.sort(key=lambda a:(a['k'],a['goal'],a['selected']))
    return summaries,records,cells


def flags(reverse):
    panel=[]
    alphabet=list(map(F,['0','1/5','1/2','4/5','1']))
    for t in sorted(range(1,7),reverse=reverse):
        count=ntrees=nstrict=nequal=0
        for p in product(alphabet[::(-1 if reverse else 1)],repeat=t):
            x,*_=s.independent(p)
            law=s.product_law(p,reverse)
            r,y,info=s.arbitrary(law)
            assert x==r==y
            eq=any(a==b for a,b,v,w in info.values())
            for pre,(a,b,stop,wait) in info.items():
                assert (a<=b)==(stop<=wait)
                assert (a==b)==(stop==wait)
            count+=1
            ntrees+=len(law)
            nstrict+=int(x>0)
            nequal+=int(eq)
        panel.append(dict(t=t,laws=count,strings=ntrees,costly=nstrict,equality=nequal))
    assert sum(a['laws']for a in panel)==19530
    for row in read("online"):
        t=int(row['t'])
        p=F(row['q'])
        r,last,advance,full,no=s.independent((p,)*t)
        assert no==(1-p)**t
        assert (r,last,advance,full)==tuple(F(row[z])for z in ('loss','end','advance','whole'))
    corr={}
    corr[(1,1,0,0)]=F(9,11)
    corr[(1,1,1,1)]=F(2,11)
    cost,relax,info=s.arbitrary(corr)
    assert (cost,relax)==(F(36,11),F(32,11))
    assert info["11"]==(F(32,11),F(36,11),F(40,11),F(36,11))
    return sorted(panel,key=lambda x:x['t'])


def stress(reverse):
    count=0
    grid=[*range(2,21),32,64,128,257,512]
    for t in sorted(grid,reverse=reverse):
        js=sorted(set([1,2,3,t//2,t-1,t]),reverse=reverse)
        for n in sorted([3*t*t,3*t*t+1,7*t*t,100*t*t],reverse=reverse):
            for k in js:
                if k>t:continue
                arms=[(0,False),(k,True)]
                if k>=2:arms.extend(((2,False),(k,False)))
                for b,terminal in arms:
                    s.accounting(n,t,k,b,terminal)
                    count+=1
    return count


def main(args):
    start=time.monotonic()
    runs=stress(args.reverse)
    summary,fit,tried=incidence(args.reverse)
    check=flags(args.reverse)
    table("shoal_incidence",summary,args.write)
    table("shoal_real",fit,args.write)
    table("shoal_flags",check,args.write)
    print(runs,"upper and lower bounds",tried,"calendars with rules",
          sum(r['laws']for r in check),"flag laws",round(time.monotonic()-start,3),flush=True)


if __name__=="__main__":
    if not __debug__:raise RuntimeError("Keep assertions")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write",action="store_true")
    parser.add_argument("--reverse",action="store_true")
    main(parser.parse_args())
