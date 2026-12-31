"""PIVOTFRAME. Recheck a changed answer with two or three unchanged neighbours.

Uses decisions in the public RULEPATCHR tables. No network execution is required.
Input and output labels for the generator remain in their displayed alphabets.
"""
from collections import defaultdict
from itertools import product
from pathlib import Path
import argparse
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bicolor_exam as two
import factortable_layout as io
import rulepatchr_cases as study
import rulepatchr_scores as scores


def by_axes(n, locations, changes, available, reverse=False):
    """Choose the second row and column. Keep the practice indices in order."""
    where = {record[:2]: j for j, record in enumerate(locations)}
    assert len(where)==len(locations) and set(changes).isdisjoint(available)
    order = sorted(range(n),reverse=reverse)
    z = {}
    for i in sorted(changes, reverse=reverse):
        a,b = changes[i]
        r,c,_ = locations[i]
        corners, frames = set(), set()
        for s in order:
            if s==r:
                continue
            for d in order:
                if d==c:
                    continue
                j,k,v = where.get((r,d)),where.get((s,c)),where.get((s,d))
                if j not in available or k not in available:
                    continue
                labels = {a,b,locations[j][2],locations[k][2]}
                if len(labels)!=4:
                    continue
                corners.add((j,k))
                if v in available and locations[v][2] not in labels:
                    frames.add((j,k,v))
        z[i] = corners,frames
    return z


def by_opposite(locations, changes, available, reverse=False):
    """Enumerate pairs of side neighbours and independently start at the fourth point."""
    across, down, edge = defaultdict(list),defaultdict(list),{}
    for i in sorted(available,reverse=reverse):
        r,c,x = locations[i]
        across[r].append(i)
        down[c].append(i)
        edge[r,c] = i
    z = {}
    for i in sorted(changes,reverse=reverse):
        r,c,_ = locations[i]
        free = lambda seq: len(set(list(changes[i])+[locations[k][2] for k in seq]))==len(seq)+2
        corners = {(u,v) for u,v in product(across[r],down[c]) if free((u,v))}
        frames = set()
        for w in edge.values():
            y,x,_ = locations[w]
            if (r,x) not in edge or (y,c) not in edge:
                continue
            triple = edge[r,x],edge[y,c],w
            if free(triple):
                frames.add(triple)
        z[i] = corners,frames
    return z


def points(n, locations, changes, available, reverse=False):
    left = by_axes(n,locations,changes,available,reverse)
    right = by_opposite(locations,changes,available,not reverse)
    assert left==right
    return left


def score(panel, fixed, stable, items, possible):
    details = []
    f = nh = nj = triangles = squares = 0
    all_three = set()
    all_four = set()
    for i in sorted(items):
        a,b = items[i]
        assert a<=possible[i][0] and b<=possible[i][1]
        if i in fixed:
            f += 1
            nh += int(bool(a))
            nj += int(bool(b))
            triangles += len(a)
            squares += len(b)
            all_three.update((i,*q) for q in a)
            all_four.update((i,*q) for q in b)
        h,k = min(a,default=(-1,-1))
        u,v,w = min(b,default=(-1,-1,-1))
        details.append(dict(**panel,cell=i,fixed=int(i in fixed),pair_count=len(a),
                            frame_count=len(b),row_side=h,col_side=k,
                            row_frame=u,col_frame=v,opposite=w))
    assert nj<=nh<=f==len(fixed) and len(all_three)==triangles and len(all_four)==squares
    assert all((i,j,k) in all_three for i,j,k,w in all_four)
    header = dict(**panel,F=f,C=len(stable),H=nh,J=nj,sides=triangles,frames=squares,
                  complete=int(nj==f and f>0),any_frame=int(nj>0))
    return header,details,all_three,all_four


def measure(tick,reverse):
    _,mat = scores.raw()
    rows = list(scores.read("cases"))
    def key(r):
        return int(r["table"]),int(r["seed"]),int(r["decay"]),r["split"]
    keep = {(*key(r),int(r["cell"])):int(r["always"]) for r in rows}
    assert len(keep)==len(rows)==324*23
    proven = {key(r):r for r in io.load("bicolor_groups")}
    assert len(proven)==324
    header,info = {},{}
    def ordered(xs):
        return sorted(xs,reverse=reverse)
    for t in ordered(study.TABLES):
        tick()
        raw = study.full(t)
        cells = raw[:300]
        idx,left,right,_ = study.assignment(t)
        changes = {i:(a,b) for i,a,b in zip(idx,left,right,strict=True)}
        rest = set(range(300))-set(changes)
        assert len(rest)==277 and len(changes)==23
        possible = points(23,cells,changes,rest,reverse)
        def add(seed,d,mask,fixed,ok):
            meta = dict(table=t,seed=seed,decay=d,split=mask)
            name = (t,seed,d,mask)
            items = points(23,cells,changes,ok,reverse)
            a,z,triples,frames = score(meta,fixed,ok,items,possible)
            assert name not in header
            header[name],info[name] = a,z
            return triples,frames
        add(0,0,"geometric",set(changes),rest)
        positions,total = two.supports(23,[v[:2] for v in raw[300:415]],
                                       [v[:2] for v in cells],reverse,tick)
        labels = {s:[v for _,_,v in study.decks(t,s)[0]] for s in ("left","right")}
        for d,mask in ordered(product((0,1),scores.control_set())):
            trials = []
            for seed in ordered(study.STARTS):
                tick()
                k=t,seed,d,mask
                check=proven[k]
                have = []
                for side in labels:
                    values = mat[t,seed,side if d else side+"0",mask]
                    hits = two.stable(values,positions,labels[side],reverse)
                    assert len(rest & hits)==int(check[side+"_clean"])
                    have.append(hits)
                common = set.intersection(*have)
                fixed,ok = common & set(changes),common & rest
                assert fixed=={i for i in changes if keep[k+(i,)]}
                assert len(fixed)==int(check["F"]) and total==int(check["matchings"])
                trials.append((fixed,ok,*add(seed,d,mask,fixed,ok)))
            fixed,ok,triangles,frames = [set.intersection(*x) for x in zip(*trials,strict=True)]
            cross = add(0,d,mask,fixed,ok)
            assert cross==(triangles,frames)
    assert len(header)==435
    return ([header[k] for k in sorted(header)],
            [row for k in sorted(info) for row in info[k]])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reverse",action="store_true")
    parser.add_argument("--elapsed",type=float,default=0.)
    parser.add_argument("--write",action="store_true")
    args=parser.parse_args()
    if not __debug__ or not 0<=args.elapsed<3600 or (args.write and args.reverse):
        raise ValueError("enable assertions and check clock, write on the first pass only")
    start=time.monotonic()
    check=scores.ticks(args.elapsed,args.write)
    def tick():
        if check()+args.elapsed>=3600:
            raise TimeoutError("one-hour limit")
    records,details=measure(tick,args.reverse)
    assert len(details)==435*23 and sum(len(str(a)) for a in records+details)<60*2**20
    for name,items in (("groups",records),("positions",details)):
        tick()
        io.save("pivotframe_"+name,items,args.write,per=2500)
    for z in records:
        if z["split"]=="geometric" or (z["decay"]==1 and z["split"]=="physical"):
            print(*(z[k] for k in ("table","seed","split","F","C","H","J","frames")))
    tick()
    print("Elapsed",time.monotonic()-start)


if __name__=="__main__":
    main()
