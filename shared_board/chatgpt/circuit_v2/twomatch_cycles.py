"""Retrospective check of incomplete patterns, including longer conflicts.

Acyclicity of all retained comparisons on a rectangle is equivalent to a
common additive explanation there. Positive arc multiplicity matters for the
minimum loss but the sign is decided by the existence of a directed cycle.
Run in the repository or Z/study, with CPython -I -B -S and assertions.
"""
from collections import Counter, defaultdict, deque
from pathlib import Path
import argparse
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import factortable_layout as io
import twomatch as tm
import twomatch_rank as rank


def graph_proof(arcs):
    """Shortest cycle by BFS, or a topological order by deleting sinks."""
    outgoing=defaultdict(set)
    parents=defaultdict(set)
    nodes=set()
    for u,v in arcs:
        outgoing[u].add(v)
        parents[v].add(u)
        nodes.update((u,v))
    order=[]
    remain=set(nodes)
    level={k:len(outgoing[k])for k in nodes}
    while remain:
        sinks={k for k in remain if not level[k]}
        if not sinks:
            break
        order.extend(sorted(sinks))
        remain-=sinks
        for k in sinks:
            for i in parents[k]:
                level[i]-=1
    if not remain:
        order.reverse()
        r={k:i for i,k in enumerate(order)}
        assert set(order)==nodes and all(r[u]<r[v]for u,v in arcs)
        return 0,order
    best=None
    for start in sorted(remain):
        todo=deque([[start]])
        seen={start}
        while todo:
            path=todo.popleft()
            if best and len(path)>=len(best):
                break
            last=path[-1]
            if start in outgoing[last]:
                best=path
                break
            for v in sorted(outgoing[last]-seen):
                if v in remain:
                    todo.append(path+[v])
                    seen.add(v)
    assert best and len(set(best))==len(best)
    assert all((x,y)in arcs for x,y in zip(best,best[1:]+best[:1],strict=True))
    return len(best),best


def closure(arcs):
    """Shortest diagonal walk by min-plus closure, including only positive lengths."""
    nodes=sorted({s for uv in arcs for s in uv})
    n=len(nodes)
    lookup={a:i for i,a in enumerate(nodes)}
    d=[[n+1]*n for _ in nodes]
    for a,b in arcs:
        d[lookup[a]][lookup[b]]=1
    for j in range(n):
        for row in d:
            if row[j]>n:
                continue
            left=row[j]
            for k,t in enumerate(d[j]):
                row[k]=min(row[k],left+t)
    return min((i[k]for k,i in enumerate(d)if i[k]<=n),default=0)


def exercise():
    from itertools import product
    links=[(2*k+x,2*((k+1)%4)+y)for k,x,y in product(range(4),range(2),range(2))]
    assert graph_proof(set())[0]==0
    # All subgraphs of the 2+2+2+2 directed cycle, including the long cycle.
    dist=Counter()
    for t in range(1<<len(links)):
        arcs={pair for j,pair in enumerate(links)if t>>j&1}
        answer,_=graph_proof(arcs)
        assert answer==closure(arcs)
        dist[answer]+=1
    assert set(dist)=={0,4,8} and sum(dist.values())==65536
    print("Toy graph checks",sorted(dist.items()))


def retained(quad,data,goals,strict,transpose):
    """Use row indices 0..114 and column indices 115..229."""
    left,right=data
    a,b=goals
    hits=set()
    for n,i in enumerate(quad[:2]):
        for m,j in enumerate(quad[2:]):
            x,y=(j,i) if transpose else (i,j)
            p=115*x+y
            la,lb=(a,b) if n==m else (b,a)
            if left[p]!=la or right[p]!=lb:
                continue
            if strict and (la in (left[116*i],left[116*j]) or
                           lb in (right[116*i],right[116*j])):
                continue
            hits.add((i,j+115)if n==m else(j+115,i))
    return hits


def k1(c,raw):
    t,s=471051822,2374233278
    engine=rank.Ranks(23,[e[:2]for e in c.full(t)[300:415]])
    data=[raw[t,s,name,"physical"]for name in ("left","right")]
    b=c.BLOCKS[t][3]
    assert tuple(b)==(0,12,14,17,5,19)
    hit=[]
    for k in (188106,97744):
        q=rank.local(engine.edges,engine.unrank(k),b)
        assert [engine.edges[i]for i in q[:2]]==[(0,22),(12,2)]
        assert len(retained(q,data,b[4:],False,False))==4
        clean=retained(q,data,b[4:],True,False)
        assert len(clean)==3 and graph_proof(clean)[0]==0
        hit.append(clean)
    assert graph_proof(set.union(*hit))[0]==4
    engine.count.cache_clear()


def read(c,label,original):
    origin="fourcorners_" if original else tm.plan.PREFIX
    prefix="twomatch_"+("first_"if original else "fresh_")
    states,_,_=tm.inputs(c,origin,False)
    short=defaultdict(dict)
    for p in io.load(prefix+"local"):
        g=(int(p["table"]),int(p["block"]))
        q=tuple(int(p[k])for k in ("row0","row1","col0","col1"))
        assert q not in short[g] and int(p["weight"])>0
        short[g][q]=int(p["weight"])
    old={}
    if original:
        for p in io.load("orderprofile_partial_orders"):
            key=tuple(int(p[k])for k in ("table","seed","block"))+(p["mode"],)
            assert key not in old
            old[key]=int(p["R"])
        assert len(old)==108
    else:
        k1(c,states)
    keys=set()
    for p in io.load(prefix+"counts"):
        t,s,b,d=(int(p[k])for k in ("table","seed","block","decay"))
        mode=p["mode"]
        base=p["split"].removesuffix("_reverse")
        swap=base!=p["split"]
        tag=label[c.TABLES.index(t)]+str(c.STARTS.index(s)+1)
        idx=tag,d,p["split"],mode,b
        assert idx not in keys
        keys.add(idx)
        v=[states[t,s,n if d else n+"0",base]for n in ("left","right")]
        block=c.BLOCKS[t][b]
        strict=mode=="strict"
        arcs=Counter()
        complete=weight=0
        for q,h in short[t,b].items():
            weight+=h
            choices=retained(q,v,block[4:],strict,swap)
            if len(choices)==4:
                complete+=h
                continue
            for e in choices:
                arcs[e]+=h
        assert (weight,complete,sum(arcs.values()))==tuple(int(p[k])for k in ("N","complete","U"))
        n,cert=graph_proof(arcs)
        assert n==closure(arcs) and n%4==0
        main=int(d and p["split"]=="physical")
        if original and main:
            assert bool(n)==bool(old[t,s,b,mode])
        pairs=int(p["C"])
        if pairs:
            assert n==4
        yield dict(fit=tag,decay=d,split=p["split"],mode=mode,block=b,
                   main=main,complete=complete,hits=sum(arcs.values()),arcs=len(arcs),
                   pair_count=pairs,shortest=n,witness=".".join(map(str,cert))or "-")
    assert len(keys)==4752


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--test",action="store_true")
    ap.add_argument("--write",action="store_true")
    args=ap.parse_args()
    if args.test:
        exercise()
        return
    rows=[]
    for tag,c,o in [("GHI",tm.plan.old,True),("JKL",tm.plan.design(),False)]:
        panels=list(read(c,tag,o))
        rows.extend(panels)
        for main in (1,0):
            for mode in ("paired","strict"):
                tally=Counter((v["shortest"],int(bool(v["pair_count"])))for v in panels
                              if v["main"]==main and v["mode"]==mode)
                print(tag,main,mode,sorted(tally.items()))
    io.save("twomatch_cycles",rows,args.write,per=3200)


if __name__=="__main__":
    if not (__debug__ and sys.flags.isolated):
        raise RuntimeError("use Python -I with assertions")
    main()
