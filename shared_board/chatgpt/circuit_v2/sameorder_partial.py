"""Remove complete assignments one rectangle at a time in SAMEORDER.

The forward calculation counts hits in the union of explicit failure sets.
Reverse uses transposed enumeration, intersects the four success sets, then
subtracts hits in that intersection from the original saved multiplicities.
"""
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
import sys
import argparse
import time
import shutil

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import sameorder_run as op
import sameorder_exact as exact
import transversal_cover as cv
from sameorder_run import io, c


def orient(groups):
    """Each arc has a true pair of source ids and a possible preferred direction."""
    nodes=sum(groups,[])
    assert len(set(nodes))==len(nodes) and all(groups)
    pos={e:i for i,e in enumerate(nodes)}
    arcs={}
    squares=[]
    for a,b in product((0,1),repeat=2):
        pairs=[]
        for e,f in product(groups[a],groups[2+b]):
            ix,jx=pos[e],pos[f]
            arcs[e,f]=(ix,jx) if a==b else (jx,ix)
            pairs.append((e,f))
        squares.append(pairs)
    return arcs,squares


def choices(squares,fn):
    return {p for j,pairs in enumerate(squares) for p in pairs if fn(j in (0,3),*p)}


def projected(squares,incidence,hit,size,reverse):
    """Return complete rectangles and per-pair selected counts in one block."""
    ones=(1<<size)-1
    selected=ones if reverse else 0
    for square in squares:
        block=0
        for p in square:
            if (p in hit)==reverse:
                block |= incidence[p]
        if reverse:
            selected &= block
        else:
            selected |= block
    complete=selected.bit_count() if reverse else size-selected.bit_count()
    return complete,{p:(incidence[p]&selected).bit_count() for p in hit}


def by_arc(arcs,mass,hit):
    return {arcs[p]:mass[p]for p in sorted(hit) if mass[p]}


def certify(n,weights,resid,L,S,old,tick=lambda:None):
    """Certify the old order and the new optimum on a submultiset."""
    T=sum(weights.values())
    assert sum(resid.values())==T-4*L
    assert all(a in weights and 0<w<=weights[a] for a,w in resid.items())
    exact.prove(n,weights,S,old,tick)
    R,order=exact.solve(n,resid,tick)
    exact.prove(n,resid,R,order,tick)
    E=S-L-R
    assert 0<=E<=2*L and R*4<=T-4*L
    assert L<=exact.cost(order,weights)-R<=3*L
    assert R<=exact.cost(old,resid)<=S-L
    return R,E,order


def main_decisions(t,edges,reverse,inputs):
    if reverse:
        a,_,b=op.archive.ind.grouping(t,*inputs)
        assert a==edges
    hits={}
    layouts=[]
    for i,block in enumerate(c.BLOCKS[t]):
        groups=op.roles(edges,block)
        arcs,squares=orient(groups)
        layouts.append((sum(map(len,groups)),arcs,squares))
        for s,mode in product(c.STARTS,op.MODES):
            k=(t,s,1,"physical")
            fn=op.array_test(k,b,mode) if reverse else op.scalar_test(k,inputs,block,mode)
            hits[s,mode,i]=choices(squares,fn)
    return hits,layouts


def tally(n,edges,layouts,hits,reverse,tick,cap):
    total=0
    mass=Counter()
    complete=Counter()
    observed=defaultdict(Counter)
    for size,bits in cv.blocks(n,edges,reverse=reverse,cap=cap):
        total+=size
        for i,(_,arcs,squares) in enumerate(layouts):
            tick()
            count={p:bits[p[0]]&bits[p[1]] for p in arcs}
            for square in squares:
                assert sum(count[k].bit_count()for k in square)==size
            mass.update({p:q.bit_count() for p,q in count.items()})
            for k,selected in hits.items():
                if k[-1]!=i:
                    continue
                a,v=projected(squares,count,selected,size,reverse)
                complete[k]+=a
                observed[k].update(v)
    assert total>0
    return total,mass,complete,observed


def run(reverse,tick):
    original={}
    panels={}
    for tag,bank in (("orders",original),("panels",panels)):
        for q in io.load("sameorder_"+tag):
            if q["decay"]=="1" and q["split"]=="physical":
                k=(int(q["table"]),int(q["seed"]),q["mode"])
                if tag=="orders":
                    k=(*k,int(q["block"]))
                assert k not in bank
                bank[k]=q
    assert len(original)==108 and len(panels)==18
    base=defaultdict(dict)
    for q in io.load("sameorder_weights"):
        base[int(q["table"])][int(q["row_donor"]),int(q["col_donor"])]=int(q["weight"])
    parts={}
    proof={}
    totals={}
    inputs=op.archive.ind.predictions() if reverse else op.scores.raw()[1]
    for t in sorted(c.TABLES,reverse=reverse):
        edges=[z[:2]for z in c.full(t)[300:415]]
        hits,layouts=main_decisions(t,edges,reverse,inputs)
        total,mass,all4,observed=tally(23,edges,layouts,hits,reverse,tick,
                                        2**16 if reverse else 2**18)
        assert dict(mass)==base[t]
        print("Count",t,total,round(tick(),2),flush=True)
        for k in sorted(hits,reverse=reverse):
            tick()
            s,mode,i=k
            n,arcs,squares=layouts[i]
            prior=original[t,s,mode,i]
            T,L,S=map(int,(prior["T"],prior["L"],prior["S"]))
            assert L==all4[k] and n==int(prior["vertices"])
            active=hits[k]
            full=by_arc(arcs,base[t],active)
            assert sum(full.values())==T
            keep={}
            for p in sorted(active):
                w=base[t][p]
                q=observed[k][p]
                kept=w-q if reverse else q
                assert 0<=kept<=w
                keep[p]=kept
                if w:
                    e,f=p
                    proof[t,s,mode,i,e,f]=dict(table=t,seed=s,mode=mode,block=i,
                        row_donor=e,col_donor=f,weight=w,kept=kept,dropped=w-kept)
            for square in squares:
                assert sum(base[t][p]-keep[p]for p in square if p in active)==L
            resid=by_arc(arcs,keep,active)
            old=[ord(u)-97 for u in prior["order"][1:]]
            R,E,order=certify(n,full,resid,L,S,old,tick)
            parts[t,s,mode,i]=dict(table=t,seed=s,mode=mode,block=i,vertices=n,
                         arcs=len(resid),T=T,L=L,S=S,U=sum(resid.values()),R=R,E=E,
                         order="s"+"".join(chr(97+a)for a in order))
        print("Orders",t,round(tick(),2),flush=True)
        for s,mode in product(c.STARTS,op.MODES):
            prior=panels[t,s,mode]
            assert int(prior["matches"])==total
            entries=[parts[t,s,mode,i]for i in range(6)]
            sums={label:sum(x[label] for x in entries) for label in "TLSURE"}
            assert all(sums[z]==int(prior[z]) for z in "TLS")
            totals[t,s,mode]=dict(table=t,seed=s,mode=mode,matches=total,**sums,
                      positive=sum(q["R"]>0 for q in entries),
                      mixed=sum(q["E"]>0 for q in entries),met=int(sums["R"]>0))
    return [("weights",[proof[k]for k in sorted(proof)]),
            ("orders",[parts[k]for k in sorted(parts)]),
            ("costs",[totals[k]for k in sorted(totals)])]


def main():
    if not __debug__ or not sys.flags.isolated:
        raise RuntimeError("use isolated Python with assertions")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reverse",action="store_true")
    parser.add_argument("--write",action="store_true")
    parser.add_argument("--elapsed",type=float,default=0.)
    args=parser.parse_args()
    assert 0<=args.elapsed<1800 and not(args.reverse and args.write)
    start=time.monotonic()
    def tick():
        clock=time.monotonic()-start
        if clock+args.elapsed>=1800:
            raise TimeoutError("SAMEORDER incomplete clock")
        return clock
    def guard():
        tick()
        if shutil.disk_usage(HERE).free<=17*2**30:
            raise OSError("free space")
        if sum(p.stat().st_size for p in io.FILES.glob("factortable_sameorder_partial_*"))>12*2**20:
            raise OSError("size")
    guard()
    output=run(args.reverse,tick)
    for label,values in output:
        guard()
        io.save("sameorder_partial_"+label,values,args.write,per=2200)
    guard()
    for z in values:
        print(*(z[q]for q in ("table","seed","mode","matches","T","L","S","U","R","E")))
    print("Elapsed",tick())


if __name__=="__main__":
    main()
