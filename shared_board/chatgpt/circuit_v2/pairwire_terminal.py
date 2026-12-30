"""PAIRWIRE. Terminal ranking after exactly two exchanges.

Structural checks are independent of the trained recurrences. Both
rank-witness families use disjoint trades. The reduction for feedback
also uses exchanges sharing a site.
"""
import argparse
from itertools import combinations,permutations,product
from math import comb
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
from pairwire import table
from pairwire_order import schedule,count


def change(h,a):
    return sum(a)-h if h in a else h


def run(n,w):
    h,a,b=w
    x=tuple(4*(j==h)+(j in a)+2*(j in b) for j in range(n))
    return x,change(change(h,a),b)


def conflict(n,i,p,z,f,form):
    a,b=(i,p),(z,f)
    if form==1:
        return (p,a,b),(z,a,b)
    if form==2:
        return (z,(i,z),(p,f)),(z,a,b)
    if form==3:
        return (z,(i,z),b),(z,a,b)
    raise ValueError(form)


def histories(n):
    """Use local histories, with no access to the other identities."""
    variants=[0]*3
    for i,p,z,f in permutations(range(n),4):
        for form in range(1,4):
            left,right=conflict(n,i,p,z,f,form)
            assert bool(set(left[1])&set(left[2]))==(form==3)
            assert set(right[1]).isdisjoint(right[2])
            x,u=run(n,left)
            y,v=run(n,right)
            assert u==i and v==f and (x[i],x[f])==(1,2)==(y[i],y[f])
            assert {k for k in range(n) if x[k]!=y[k]}=={p,z}
            endings=[(5,2,1,6),(2,5,1,6),(0,7,1,6)]
            assert (x[p],x[z],y[p],y[z])==endings[form-1]
            variants[form-1]+=1
    return variants


def covers(n):
    # S and T are the heavy columns at empty sites marked only on
    # the first and only on the second exchange respectively.
    tests=[]
    for i,p,z,f in permutations(range(n),4):
        for form in (1,2):
            a,b=conflict(n,i,p,z,f,form)
            x,_=run(n,a)
            y,_=run(n,b)
            tests.append((i,p,z,f,form,x,y))
    goal=(1<<len(tests))-1
    patterns=set()
    for s,t in product(range(1<<n),repeat=2):
        def permitted(z,j):
            # Relax: any weight allowed for an original holder, and
            # no restriction on unmarked bystanders outside the four.
            return z>=4 or bool(((s if z==1 else t)>>j)&1)
        mask=0
        for k,(i,p,z,f,form,x,y) in enumerate(tests):
            active=not permitted(x[i],i) and not permitted(x[f],f)
            active=active and any(permitted(v[p],p) and permitted(v[z],z)
                                  for v in (x,y))
            forward=not (s>>i)&1 and not (t>>f)&1
            forward=forward and bool((s>>p)&1 or (t>>(z if form==1 else p))&1)
            assert active==forward
            if active:
                mask|=1<<k
        patterns.add(mask)
    patterns.discard(0)
    sizes=sorted(w for w in patterns if not any(
        z!=w and w|z==z for z in patterns))
    k=0
    for d in (1,2,3):
        for subset in combinations(sizes,d):
            k+=1
            mask=0
            for z in subset:
                mask|=z
            assert mask!=goal
    d,words=schedule(n)
    assert d==4
    witness=0
    for j in range(d):
        next_set=sum(1<<k for k,(i,p,*rest) in enumerate(tests)
                     if (words[p]>>j)&1 and not (words[i]>>j)&1)
        assert next_set in patterns
        witness|=next_set
    assert witness==goal
    return dict(n=n,criteria=len(tests),assignments=4**n,distinct=len(patterns),
                maxima=len(sizes),shorter=k,minimum=d)


def delay(n):
    # The minimum noninteractive length can be split in ANY proportion.
    d,ids=schedule(n)
    full=(1<<d)-1
    pairs=list(combinations(range(n),2))
    examples=0
    ranks=0
    for a in pairs:
        for h in range(n):
            # Compute each sender's contribution from the first input only.
            v=[(ids[i] if i!=h else 0) if i in a else full*(i==h)
               for i in range(n)]
            counts=[sum(x>>j&1 for x in v)for j in range(d)]
            local=[]
            for i in range(n):
                if i not in a:
                    local.append(int(h==i))
                elif h==i:
                    local.append(0)
                else:
                    # The LARGEST inspected clean mean is zero or G.
                    readings={counts[j]for j in range(d)if not (ids[i]>>j)&1}
                    assert readings and max(readings) in (0,2)
                    local.append(int(2 not in readings))
            assert sum(local)==1 and local[change(h,a)]==1
            for b in pairs:
                # This is the no-communication, one-exchange comparison.
                scores=[(0 if i in b else 3) if local[i] else int(i in b)
                        for i in range(n)]
                end=change(change(h,a),b)
                assert max(scores)==scores[end] and scores.count(max(scores))==1
                examples+=1
                ranks+=int(set(a).isdisjoint(b))
    assert examples==n*comb(n,2)**2
    assert ranks==n*comb(n,2)*comb(n-2,2)
    return dict(n=n,columns=d,cap=comb(d,d//2),before=comb(d-1,(d-1)//2),
                splits=d+1,events=examples,disjoint=ranks)


def extra(n):
    # The virtual last partner is an initially empty, unmarked spectator.
    # The tags for all data sites are determined by the FIRST local inputs.
    rows=0
    graded=0
    for f in range(n):
        sites=[x for x in range(n) if x!=f]
        for a in combinations(sites,2):
            for h in sites:
                x,v=run(n,(h,a,(h,f)))
                assert v==(change(h,a) if h in a else f) and x[f]==2
                assert all(x[i]==6*(i==h)+(i in a)for i in sites)
                for i in a:
                    if i!=h:
                        assert (v==i)==(change(h,a)==i)
                        assert v in (i,f)
                        graded+=1
                rows+=1
    assert rows==n*(n-1)*comb(n-1,2)
    return rows,graded


def tests(n):
    a,b,c=histories(n)
    jobs,checks=extra(n)
    expected=n*(n-1)*(n-2)*(n-3)
    assert a==b==c==expected
    return dict(n=n,first=a,second=b,shared=c,embed=jobs,comparisons=checks)


def main(write,reverse):
    for key,fun,sizes in [("cover",covers,(4,5)),("scores",delay,range(4,17)),
                          ("histories",tests,range(4,15))]:
        data=[fun(n) for n in (reversed(sizes) if reverse else sizes)]
        if reverse:
            data.reverse()
        table("terminal_"+key,data,write)
        print(data if key=="cover" else
              {k:sum(x[k] for x in data)for k in list(data[0])[-2:]})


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
