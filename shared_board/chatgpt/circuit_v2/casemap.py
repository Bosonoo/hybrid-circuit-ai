"""CASEMAP. Can the writer's own component answers jointly imply the right place? Examiner only."""
import argparse
import csv
import io
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from mapfold import ROOTS,quartet,source,v,TABLES

INDEX={v.signature(s):s for s in (*v.COLOURS,*v.ROUTES,v.HOME,"none")}


def piece(r):
    return "" if int(r["limit"]) else INDEX.get(r["answer"],"")


def opposite(x):
    if x not in v.COLOURS:
        return ""
    return v.COLOURS[1-v.COLOURS.index(x)]


def bind(colour,red):
    if colour not in v.COLOURS or red not in v.ROUTES:
        return ""
    return v.ROUTES[v.COLOURS.index(colour)^v.ROUTES.index(red)]


def audit_one(g,s,w,j):
    def answer(q,x=j,y=w):
        return piece(g[s,y,x,q])
    # All ordinary questions and controls share the exact post-account snapshot.
    assert len({g[s,t,j,q]["prefix"] for t in v.WORDINGS for q in range(8)})==1
    assert not v.bits(j)[4]
    target=v.gold(j)
    current,red=answer(3),answer(6)
    joined=bind(current,red)
    direct=int(answer(4)==target[4])
    right=int(joined==target[4])
    def both(x,y):
        return int(x==target[3] and y==target[6])
    def available(q):
        return int(any(answer(q,y=t)==target[q] for t in v.WORDINGS))
    accurate=both(current,red)
    assert not accurate or right
    return dict(direct=direct,studio=int(answer(4,j^16)==v.HOME),current=int(current==target[3]),
         red=int(red==target[6]),usable=int(bool(joined)),joined=right,accurate=accurate,
         cancel=right-accurate,repair=right*(1-direct),spoiled=(1-right)*direct,
         supported=accurate*(1-direct),invalid=int(not joined),
         last=both(answer(2),red),reverse=both(opposite(answer(1)),red),
         last_join=int(bind(answer(2),red)==target[4]),
         reverse_join=int(bind(opposite(answer(1)),red)==target[4]),
         supplied_case=int(bind(target[3],red)==target[4]),
         supplied_route=int(bind(current,target[6])==target[4]),
         sham=int(bind(current,answer(6,j^4))==target[4]),
         # Exploratory after the initial CASEMAP table. These use only the two case movements.
         first_route=int(red==v.ROUTES[v.bits(j)[2]^v.bits(j)[3]]),
         final_route=int(red==v.ROUTES[1^v.bits(j)[2]^v.bits(j)[3]]),
         bakery=int(red=="bakery"),hall=int(red=="hall"),
         either=available(3)*available(6),either_case=available(3),either_red=available(6))


def panel(g,s,w):
    rows=[]
    for r in ROOTS:
        world=[audit_one(g,s,w,j) for j in quartet(r)]
        row={k:sum(u[k] for u in world) for k in world[0]}
        assert row["joined"]==row["direct"]+row["repair"]-row["spoiled"]
        assert row["accurate"]+row["cancel"]==row["joined"]
        assert row["accurate"]<=row["either"] and row["usable"]+row["invalid"]==4
        assert row["current"]==row["supplied_route"] and row["red"]==row["supplied_case"]
        assert row["first_route"]+row["final_route"]==row["bakery"]+row["hall"]<=4
        rows.append(dict(root=r,**row))
    metrics={k:sum(r[k] for r in rows) for k in rows[0] if k!="root"}
    metrics.update({"all_"+k:sum(int(r[k]==4) for r in rows) for k in rows[0] if k!="root"})
    return rows,metrics


def audit(stream=None):
    totals=defaultdict(list)
    for label,g in source.joined() if stream is None else stream:
        for s in v.TELLINGS:
            for w in v.WORDINGS:
                rows,metrics=panel(g,s,w)
                tag=dict(**label,telling=s,wording=w)
                totals["panels"].append(dict(**tag,**metrics))
                totals["quartets"].extend(dict(**tag,**r) for r in rows)
            # Either-wording credit is counted once per telling.
            assert all(totals["panels"][-1][k]==totals["panels"][-2][k] for k in metrics if "either" in k)
    return totals


def export(build):
    for k,rows in audit().items():
        f=io.StringIO()
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
        path=TABLES/("casemap_"+k+".csv")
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
