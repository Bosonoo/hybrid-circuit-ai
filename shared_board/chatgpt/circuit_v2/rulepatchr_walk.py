"""Complete trace of one changed address, using only Python and public rows.

Run from the study directory with python -I -B -S rulepatchr_walk.py.
Default D1, practice index 59 is the illustration in BICOLOR_CHECKS.md.
--geometry reads no model results. Input and output positions start at zero.
"""
from functools import cache
from itertools import product
from pathlib import Path
import argparse
import csv
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import rulepatchr_cases as design

ROOT=Path(__file__).resolve().parent/"metrics"


def extensions(n, edges, chosen):
    """Count completions by removing fixed rows and columns, then expanding by row."""
    if len({i for i,j in chosen})!=len(chosen) or len({j for i,j in chosen})!=len(chosen):
        return 0
    masks=[0]*n
    left=(1<<n)-1
    for r,c in edges:
        masks[r]|=1<<c
    for r,c in chosen:
        if not (masks[r] & (1<<c)):
            return 0
        left^=1<<c
    work=[v&left for i,v in enumerate(masks) if all(i!=r for r,c in chosen)]
    work.sort(key=int.bit_count)

    @cache
    def visit(available):
        if available==0:
            return 1
        choices=available & work[len(work)-available.bit_count()]
        count=0
        while choices:
            bit=choices & -choices
            count+=visit(available^bit)
            choices^=bit
        return count
    ways=visit(left)
    visit.cache_clear()
    return ways


def geometry(table, ix):
    raw=design.full(table)
    r,c,_=raw[ix]
    edges=[a[:2] for a in raw[300:415]]
    assert (r,c) not in edges
    lhs=[j for j,xy in enumerate(edges) if xy[0]==r]
    rhs=[k for k,xy in enumerate(edges) if xy[1]==c]
    pieces=[(j,k,extensions(23,edges,[edges[j],edges[k]])) for j,k in product(lhs,rhs)]
    total=extensions(23,edges,[])
    assert sum(w for j,k,w in pieces)==total>0
    return pieces


def lines(name,t,s):
    for f in sorted(ROOT.glob("factortable_rulepatchr_"+name+"_???.csv")):
        with f.open(encoding="utf-8",newline="") as src:
            for row in csv.DictReader(src):
                if (int(row["table"]),int(row["seed"]),row["split"])==(t,s,"physical"):
                    yield row


def decisions(t,s,arm):
    rows=[r for r in lines("letters",t,s) if r["arm"]==arm]
    assert rows and [int(q["stripe"]) for q in rows]==list(range(len(rows)))
    out="".join(q["choices"] for q in rows).replace(".","")
    assert len(out)==115*115
    return ["abcdefghijklmnopqrstuvwx".index(x) for x in out]


def walkthrough(table=0,start=0,cell=59,only_geometry=False):
    t,s=design.TABLES[table],design.STARTS[start]
    idx,L,R,_=design.assignment(t)
    place=idx.index(cell)
    goals=(L[place],R[place])
    pieces=geometry(t,cell)
    if only_geometry:
        return pieces
    lhs,rhs=decisions(t,s,"left"),decisions(t,s,"right")
    result=[]
    for j,k,ways in pieces:
        u,v=lhs[115*j+k],rhs[115*j+k]
        hit=int((u,v)==goals)
        copy=int(any(a[116*i]==y for a,y in [(lhs,goals[0]),(rhs,goals[1])] for i in (j,k)))
        result.append([j,k,ways,u,v,hit,copy])
    [ref]=[r for r in lines("cases",t,s) if int(r["cell"])==cell and int(r["decay"])==1]
    live=[r for r in result if r[2]]
    keys="support paired copied strict always always_clean".split()
    pairs=sum(a for *_,a,b in live)
    copies=sum(b for *_,a,b in live)
    strict=sum(a*(1-b) for *_,a,b in live)
    assert (len(live),pairs,copies,strict,int(len(live)==pairs),
            int(len(live)==strict))==tuple(int(ref[k]) for k in keys)
    return result


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--table",choices=list("DEF"),default="D")
    ap.add_argument("--start",type=int,choices=[1,2,3],default=1)
    ap.add_argument("--cell",type=int,default=59)
    ap.add_argument("--geometry",action="store_true")
    args=ap.parse_args()
    i="DEF".index(args.table)
    t=design.TABLES[i]
    special,left,right,_=design.assignment(t)
    if args.cell not in special:
        ap.error("choose a changed practice index from "+str(list(special)))
    p=special.index(args.cell)
    trials=walkthrough(i,args.start-1,args.cell,args.geometry)
    print("row, column, clean",*design.full(t)[args.cell],"goals",left[p],right[p])
    print("edge_r edge_c completions"+("" if args.geometry else " left right paired copy"))
    for line in trials:
        print(*line)
    print("distinct assignments",sum(q[2] for q in trials))
    if not args.geometry:
        print("paired across assignments",sum(r[2]*r[5] for r in trials))
        print("strict across assignments",sum(r[2]*r[5]*(1-r[6]) for r in trials))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    main()
