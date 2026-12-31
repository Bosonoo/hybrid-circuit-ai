"""SAMEORDER. Minimize lost paired successes, using frozen decisions only."""
import argparse
from collections import Counter
from pathlib import Path
import shutil
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import fourcorners_cases as c
import fourcorners_scores as scores
import fourcorners_enumerate as archive
import sameorder_exact as exact
import sameorder_count as project
import factortable_layout as io

MODES = ("paired","strict")
PREFIX = "sameorder_"


def inventory():
    """Independent observable totals from the earlier histograms."""
    counts, fixed, sums = Counter(), Counter(), Counter()
    checks = Counter()
    def idx(r):
        return (*archive.bounds_index(r),r["mode"])
    for row in archive.data("hist"):
        k=idx(row)
        n=int(row["matches"])
        sums[k]+=int(row["X"])*n
        counts[k]+=n
    for row in archive.data("patterns"):
        if row["mode"] not in MODES:
            continue
        k=idx(row)
        n=int(row["matches"])
        checks[k]+=n
        mask=int(row["pattern"])
        assert mask.bit_count()==int(row["complete"])
        for b in range(6):
            fixed[k,b]+=n*((mask>>b)&1)
    assert len(counts)==len(sums)==792 and checks==counts
    return counts,fixed,sums


def roles(edges, block):
    r,s,c0,c1=block[:4]
    # Independent roles. The first two groups identify the two rows.
    groups=[[i for i,z in enumerate(edges) if z[k]==j]
            for k,j in [(0,r),(0,s),(1,c0),(1,c1)]]
    assert len(set(sum(groups,[])))==sum(len(q) for q in groups)
    assert all(groups)
    return groups


def graph(groups, masses, test):
    """One vertex per local donor. Include each compatible pair at most once."""
    vertices=sum(groups,[])
    rank={q:j for j,q in enumerate(vertices)}
    capacity={}
    seen=set()
    for i in (0,1):
        for j in (0,1):
            for e in groups[i]:
                for f in groups[j+2]:
                    weight=masses[e,f]
                    if not weight:
                        continue
                    if test(i==j,e,f):
                        left,right=rank[e],rank[f]
                        arc=(left,right) if i==j else (right,left)
                        assert arc not in capacity
                        capacity[arc]=weight
                        seen.add((e,f))
    assert len(seen)==len(capacity)
    return len(vertices),capacity


def scalar_test(k, readings, block, mode):
    t,s,d,h=k
    a,b=block[4:]
    matrices=[readings[t,s,z if d else z+"0",h] for z in ("left","right")]

    def accept(diagonal,e,f):
        desired = (a,b) if diagonal else (b,a)
        for table,y in zip(matrices,desired,strict=True):
            if table[115*e+f]!=y:
                return False
            if mode=="strict" and y in (table[116*e],table[116*f]):
                return False
        return True
    return accept


def array_test(k, fields, mode):
    hit,copy,_=fields[k]
    valid=hit if mode=="paired" else (hit & ~copy)
    return lambda diagonal,e,f: bool(valid[e,f])


def block_record(key, b, n, weights, lower, tick):
    best,order=exact.solve(n,weights,tick)
    exact.prove(n,weights,best,order,tick)
    assert lower<=best<=sum(weights.values())
    return dict(table=key[0],seed=key[1],decay=key[2],split=key[3],mode=key[4],
                block=b,vertices=n,arcs=len(weights),T=sum(weights.values()),
                L=lower,S=best,excess=best-lower,
                order="s"+"".join(chr(97+v) for v in order))


def summary(key,tallies,total,sums):
    q=tallies
    T=sum(r["T"] for r in q)
    L=sum(r["L"] for r in q)
    S=sum(r["S"] for r in q)
    assert T==sums[key] and 0<=L<=S<=T<=24*total
    return dict(table=key[0],seed=key[1],decay=key[2],split=key[3],mode=key[4],
                matches=total,T=T,L=L,S=S,excess=S-L,met=int(S>L),
                zero=sum(r["S"]>0 and r["L"]==0 for r in q),
                extra=sum(r["excess"]>0 for r in q))

def panels(entries):
    lookup={(q["table"],q["seed"],q["decay"],q["split"],q["mode"]):q for q in entries}
    assert len(lookup)==792
    out=[]
    for t in c.TABLES:
        for seed in c.STARTS:
            for mode in MODES:
                active=t,seed,1,"physical",mode
                reference=lookup[active]
                controls=[r for k,r in lookup.items() if k!=active and
                          (k[0],k[1],k[4])==(t,seed,mode)]
                assert len(controls)==43
                assert all(r["matches"]==reference["matches"] for r in controls)
                top=max(r["S"] for r in controls)
                out.append(dict(**reference,other=top,ties=sum(r["S"]==top for r in controls),
                                equal=sum(r["S"]==reference["S"] for r in controls),
                                delta=reference["S"]-top))
    return out


def run(reverse, tick):
    rows,graphs,projection={},{},{}
    counts,fixed,sums=inventory()
    if reverse:
        arrays,ordinary=archive.ind.predictions()
    else:
        _,readings=scores.raw()
    tick()
    for t in sorted(c.TABLES,reverse=reverse):
        edges=[p[:2]for p in c.full(t)[300:415]]
        layouts=c.BLOCKS[t]
        corners=[u for b in layouts for u in c.sites(b)]
        groups=[roles(edges,block)for block in layouts]
        if reverse:
            check,_,arrays_t=archive.ind.grouping(t,arrays,ordinary)
            assert check==edges
        total,masses=project.census(23,edges,corners,reverse,tick)
        for (i,j),m in masses.items():
            projection[t,i,j]=dict(table=t,row_donor=i,col_donor=j,weight=m)
        print("Projected",t,total,len(masses),round(tick(),2),flush=True)
        for key in sorted((k for k in counts if k[0]==t),reverse=reverse):
            assert counts[key]==total and key[-1] in MODES
            tick()
            selected=[]
            for b in sorted(range(6),reverse=reverse):
                if reverse:
                    test=array_test(key[:4],arrays_t,key[-1])
                else:
                    test=scalar_test(key[:4],readings,layouts[b],key[-1])
                n,w=graph(groups[b],masses,test)
                q=block_record(key,b,n,w,fixed[key,b],tick)
                graphs[(*key,b)]=q
                selected.append(q)
            rows[key]=summary(key,selected,total,sums)
        print("Bound",t,round(tick(),2),flush=True)
    assert len(graphs)==4752 and len(rows)==792
    data=[rows[k]for k in sorted(rows)]
    return [("weights",[projection[k] for k in sorted(projection)]),
            ("orders",[graphs[k] for k in sorted(graphs)]),
            ("costs",data),("panels",panels(data))]


def main():
    if not __debug__ or not sys.flags.isolated:
        raise RuntimeError("use isolated Python with assertions")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reverse",action="store_true")
    parser.add_argument("--write",action="store_true")
    parser.add_argument("--elapsed",type=float,default=0.)
    args=parser.parse_args()
    assert 0<=args.elapsed<3600 and not(args.reverse and args.write)
    start=time.monotonic()
    def tick():
        clock=time.monotonic()-start
        if clock+args.elapsed>=3600:
            raise TimeoutError("SAMEORDER clock")
        return clock
    def guard():
        tick()
        if shutil.disk_usage(HERE).free<=17*2**30:
            raise OSError("free space")
        if sum(p.stat().st_size for p in io.FILES.glob("factortable_sameorder_*"))>40*2**20:
            raise OSError("size")
    guard()
    output=run(args.reverse,tick)
    for label,values in output:
        guard()
        io.save(PREFIX+label,values,args.write,per=2200)
    guard()
    for z in values:
        print(*(z[q]for q in ("table","seed","mode","matches","T","L","S","excess","other")))
    print("Elapsed",tick())


if __name__=="__main__":
    main()
