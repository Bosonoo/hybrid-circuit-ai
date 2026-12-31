"""FOURCORNERSR | Reconstruct intact exclusions and check the prospective gates.

No fitting, neural libraries or private files. --original applies the identical
calculation to the discovery tables and labels them G, H and I. Default J, K, L.
"""
from collections import Counter, defaultdict
from functools import cache
from pathlib import Path
from time import monotonic
import argparse
import math
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import factortable_layout as io
import fourcornersr as plan


def matching_count(n, edges, reverse=False):
    """Count full matchings, starting from low-degree rows (columns on replay)."""
    assert n > 0 and len(set(edges)) == len(edges)
    adj = [0]*n
    for r,c in edges:
        assert 0 <= r < n and 0 <= c < n
        if reverse:
            r,c = c,r
        adj[r] |= 1<<c
    adj.sort(key=lambda v:(v.bit_count(),-v if reverse else v))

    @cache
    def rec(remaining):
        if remaining == 0:
            return 1
        avail = remaining & adj[n-remaining.bit_count()]
        result = 0
        while avail:
            bit = avail & -avail
            result += rec(remaining ^ bit)
            avail ^= bit
        return result
    try:
        return rec((1<<n)-1)
    finally:
        rec.cache_clear()


def keep(edges, block, left, right):
    """In either network each participating donor must avoid BOTH symbols."""
    x,y,u,v,a,b = block
    assert len({x,y})==len({u,v})==len({a,b})==2
    assert len(edges)==len(left)==len(right)
    return [(r,c) for i,(r,c) in enumerate(edges)
            if (r not in (x,y) and c not in (u,v))
            or (left[i] not in (a,b) and right[i] not in (a,b))]


def moments(hist):
    assert hist and all(0<=i<64 and int(w)==w>0 for i,w in hist.items())
    n = sum(hist.values())
    a = n-hist.get(0,0)
    b = max(i.bit_count() for i in hist)
    h = sum(i.bit_count()*w for i,w in hist.items())
    f = tuple(sum(w for i,w in hist.items() if i & (1<<j)) for j in range(6))
    assert sum(f)==h and a<=h<=a*b<=6*n
    return n,a,b,h,f


def flags(n,a,b,h,best_a,best_b,practice,clear):
    assert 0<=best_b<=6 and 0<=best_a<=n
    assert 0<=a<=n and 0<=b<=6 and a<=h<=a*b
    return dict(primary=int(practice and clear and a>best_a and b>best_b),
                majority=int(2*a>n),strength=int(h>6*best_a),
                controls_zero=int(best_b==0))


def decode(k,expected):
    ans = tuple(ord(x)-97 for x in k.replace(".",""))
    assert len(ans)==expected and all(0<=x<=23 for x in ans)
    return ans


def load(c,prefix,reverse=False):
    runs = {}
    panels = defaultdict(set)
    cuts = set(c.principal_masks())
    practice,unclear = {},{}
    for r in io.load(prefix+"runs"):
        k = t,s,arm = int(r["table"]),int(r["seed"]),r["arm"]
        assert int(r["step"])==8000
        assert r["split"] not in panels[k]
        panels[k].add(r["split"])
        v = (r["model"],r["hidden"],r["practice"],r["monitor"],r["reserved"])
        assert runs.setdefault(k,v)==v
    assert set(runs)==set(c.order()) and all(x==cuts for x in panels.values())
    raw={}
    for k in sorted(runs,reverse=reverse):
        t,s,arm = k
        practice[k] = int(decode(runs[k][2],300)==tuple(y for _,_,y in c.decks(t,arm)[0]))
        raw[k] = decode(runs[k][3],115)
        unclear[k] = raw[k].count(23)
    patterns = defaultdict(Counter)
    controls = {*cuts,*(x+"_reverse" for x in cuts)}
    for r in io.load(prefix+"patterns"):
        key = int(r["table"]),int(r["seed"]),int(r["decay"]),r["split"],r["mode"]
        i = int(r["pattern"])
        assert i not in patterns[key] and i.bit_count()==int(r["complete"])
        patterns[key][i] = int(r["matches"])
    base = [(t,s,d,g) for t in c.TABLES for s in c.STARTS for d in (0,1)
            for g in sorted(controls)]
    assert len(base)==396 and set(patterns)=={(*k,m) for k in base
            for m in ("paired","strict","eligible")}
    return raw,patterns,base,practice,unclear


def analyze(c,prefix,names,reverse,tick,write):
    raw,hist,base,practice,unclear = load(c,prefix,reverse)
    full=all(practice.values())
    clear=not any(unclear.values())
    totals={}
    available={}
    strict={}
    outs=[]
    evidence=[]
    summary=[]
    for t in sorted(c.TABLES,reverse=reverse):
        edges=[(r,q) for r,q,_ in c.full(t)[300:415]]
        totals[t] = matching_count(23,edges,reverse)
        assert totals[t] > 0
        for s in sorted(c.STARTS,reverse=reverse):
            for d in sorted([0,1],reverse=reverse):
                tag = "" if d else "0"
                left,right = (raw[t,s,x+tag] for x in ("left","right"))
                counts=[0]*6
                for j in sorted(range(6),reverse=reverse):
                    tick()
                    allowed=keep(edges,c.BLOCKS[t][j],left,right)
                    counts[j]=matching_count(23,allowed,reverse)
                    evidence.append(dict(table=t,seed=s,decay=d,block=j,
                                         edges=len(allowed),eligible=counts[j]))
                available[t,s,d]=tuple(counts)
        print("Assignments",t,totals[t],round(tick(),3),flush=True)
    for key in sorted(base,reverse=reverse):
        t,s,d,g=key
        e=available[t,s,d]
        n,a,b,h,f = moments(hist[key+("strict",)])
        ne,_,_,u,fe = moments(hist[key+("eligible",)])
        np,ap,bp,hp,fp = moments(hist[key+("paired",)])
        assert n==ne==np==totals[t] and e==fe and u==sum(e)
        assert h<=u and h<=hp and a<=ap and b<=bp
        assert all(x<=y and x<=z for x,y,z in zip(f,fe,fp,strict=True))
        strict[key]=a,b,h,u
        r=dict(table=t,seed=s,decay=d,split=g,N=n,A=a,B=b,H=h,U=u)
        r.update({f"hit{j}":val for j,val in enumerate(f)})
        outs.append(r)
    for i,t in enumerate(c.TABLES):
        for j,s in enumerate(c.STARTS):
            main=(t,s,1,"physical")
            alt=[x for x in base if x[:2]==main[:2] and x!=main]
            assert len(alt)==43
            a,b,h,u=strict[main]
            n=totals[t]
            best_a=max(strict[k][0] for k in alt)
            best_b=max(strict[k][1] for k in alt)
            active=[k for k in raw if k[:2]==main[:2]]
            r=dict(pair=names[i]+str(j+1),table=t,seed=s,N=n,
                   practice=sum(practice[k] for k in active),
                   unclear=sum(unclear[k] for k in active),
                   B=b,maxB=best_b,A=a,maxA=best_a,H=h,U=u,
                   U0=sum(available[t,s,0]))
            r.update(flags(n,a,b,h,best_a,best_b,full,clear))
            summary.append(r)
    for name,items,extra in [("availability",evidence,["decay","block"]),
                             ("counts",outs,["decay","split"])]:
        seq=sorted(items,key=lambda r:tuple(r[x] for x in ["table","seed",*extra]))
        io.save(prefix+"away_"+name,seq,write)
    io.save(prefix+"away_summary",summary,write)
    print("Practice",sum(practice.values()),"of",len(practice),
          "ties",sum(unclear.values()),"of",len(raw)*115)
    print(*summary[0].keys())
    for r in summary:
        print(*r.values())
    for k in ("primary","majority","strength","controls_zero"):
        print(k,sum(r[k] for r in summary),"of",len(summary))


def main():
    start=monotonic()
    par=argparse.ArgumentParser(description=__doc__)
    par.add_argument("--original",action="store_true")
    par.add_argument("--reverse",action="store_true")
    par.add_argument("--write",action="store_true")
    par.add_argument("--elapsed",type=float,default=0.0)
    a=par.parse_args()
    if a.reverse and a.write:
        par.error("replay never writes")
    assert math.isfinite(a.elapsed) and a.elapsed>=0
    def tick():
        used=monotonic()-start
        if used+a.elapsed>3600:
            raise TimeoutError("availability allowance exhausted")
        return used
    if a.original:
        analyze(plan.old,"fourcorners_","GHI",a.reverse,tick,a.write)
    else:
        analyze(plan.design(),plan.PREFIX,"JKL",a.reverse,tick,a.write)
    print("Elapsed",round(tick(),3))


if __name__=="__main__":
    if not __debug__ or not sys.flags.isolated:
        raise RuntimeError("run isolated Python with assertions enabled")
    main()
