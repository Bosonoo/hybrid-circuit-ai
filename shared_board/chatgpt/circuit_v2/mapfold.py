"""MAPFOLD. Public-only audit of following the violin through a change of case and destination."""
from collections import defaultdict,Counter
from pathlib import Path
import argparse
import csv
import io
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import bearings as source
from bearings import v,TABLES

ORDER=(0,2,4,6)
ROOTS=tuple(j for j in range(64) if not j&22)


def quartet(root):
    assert root in ROOTS
    ids=[root^k for k in ORDER]
    gold=[v.gold(j) for j in ids]
    assert all(v.gold(j|16)[4]==v.HOME for j in ids)
    assert {q[3] for q in gold}==set(v.COLOURS)
    assert {q[6] for q in gold}==set(v.ROUTES)
    assert len({(q[3],q[6]) for q in gold})==4
    for x in (1,2):
        assert all(gold[j][4]!=gold[j^x][4] for j in range(4))
    assert all(gold[j][4]==gold[j^3][4] for j in range(4))
    return ids


def panel(matrix):
    out=[]
    for root in ROOTS:
        ids=quartet(root)
        rows=[matrix[j] for j in ids]
        here=[row[4] for row in rows]
        named=[row[3] for row in rows]
        red=[row[6] for row in rows]
        present=[a*b for a,b in zip(named,red)]
        together=sum(a*b for a,b in zip(present,here))
        across=int(all(here))
        all_clues=int(all(present))
        out.append(dict(group=root,present=sum(present),known_missing=sum(present)-together,
            container=sum(named),red=sum(red),destination=sum(here),together=together,
            studio=sum(matrix[j|16][4] for j in ids),
            order_pairs=here[0]*here[1]+here[2]*here[3],
            map_pairs=here[0]*here[2]+here[1]*here[3],
            all_locations=across,all_clues=all_clues,combined=across*all_clues,
            complete=int(all(all(row) for row in rows))))
    counts={k:sum(r[k] for r in out) for k in out[0] if k!="group"}
    assert counts["studio"]+counts["destination"]==sum(matrix[j][4] for j in range(64))
    assert counts["present"]==counts["known_missing"]+counts["together"]
    assert counts["all_locations"]*2<=min(counts["order_pairs"],counts["map_pairs"])
    return counts,out


def audit():
    totals=defaultdict(list)
    linked=defaultdict(list)
    for label,g in source.joined():
        for telling in v.TELLINGS:
            points={w:[[int(g[telling,w,j,q]["correct"]) for q in range(8)] for j in range(64)]
                        for w in v.WORDINGS}
            points["both"]=[[min(p[j][q] for p in points.values()) for q in range(8)] for j in range(64)]
            for j in range(64):
                assert len({g[telling,w,j,q]["prefix"] for w in v.WORDINGS for q in range(8)})==1
            for w,m in points.items():
                tag=dict(**label,telling=telling,wording=w)
                scores,lines=panel(m)
                totals["panels"].append(dict(**tag,**scores))
                totals["quartets"].extend(dict(**tag,**x) for x in lines)
                if w!="both":
                    linked[label["actor"],label["course"]].append((label["seed"],label["verified"],scores))
    for (a,c),groups in sorted(linked.items()):
        signed=[s for i,vf,s in groups if vf]
        if not signed:
            continue
        complete=Counter(i for i,vf,s in groups if vf)=={1:4,2:4,3:4}
        least=min(s["all_locations"] for s in signed)
        totals["families"].append(dict(actor=a,course=c,confirmed=len(signed),
               done=int(complete),minimum=least,maximum=max(s["all_locations"] for s in signed),
               quartets=sum(s["all_locations"] for s in signed),out_of=8*len(signed),
               passes=int(least>=4) if complete else "pending"))
    return totals


def export(build):
    for k,rows in audit().items():
        f=io.StringIO()
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
        path=TABLES/("mapfold_"+k+".csv")
        raw=f.getvalue().encode()
        assert len(raw)<940000
        if build:
            path.write_bytes(raw)
        assert path.read_bytes()==raw
        print(k,len(rows),v.signature(rows))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--build",action="store_true")
    export(p.parse_args().build)
