"""FOREDECK. Measure the requested action separately from restored names."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from foredeck_counts import rows,buckets,verify,pin,ARMS
from foredeck_marks import RATINGS
from report import output

KEYS=("association","goal","use","effect","coherent")


def rate():
    verify()
    items=buckets(list(rows("items","foredeck")),"seed")
    origin=buckets([r for r in rows("items","seedbed")if r["arm"]=="held"and r["draw"]==0],
                   "seed","panel","j")
    old={(v["seed"],v["num"]):v for v in rows("grade","seedbed")}
    table=[];ratings=[];visits=[]
    for x in rows("runs","foredeck"):
        i=x["seed"]
        if i not in RATINGS:continue
        proof,bits=RATINGS[i]
        marks=bits.split()
        assert proof==x["cards"]and len(marks)==x["counted"]
        assert all(len(v)==5 and set(v)<=set("01")for v in marks)
        for k,v in enumerate(marks):
            ratings.append(dict(seed=i,num=k+1,**dict(zip(KEYS,map(int,v),strict=True))))
        assert pin(items[i,])==x["items"]
        full={}
        for a in ARMS:
            group=[]
            for row in items[i,]:
                if row["arm"]!=a or row["panel"]=="cancel":continue
                n=row["num"]
                bit=marks[n-1]if n else"00000"
                ok=int(bit=="11111"and row["ended"]and not row["invalid"])
                j=row["j"];p=row["panel"]
                full[a,j,p]=ok
                before,=origin[i,p,j]
                prior=old[i,before["num"]]["valid"]if before["num"]else 0
                diff=int(a=="natural"and bool(prior)!=(bit=="11111"))
                group.append(dict(seed=i,arm=a,panel=p,j=j,num=n,**dict(zip(KEYS,map(int,bit),strict=True)),
                    finished=ok,mentions=row["mentioned"],misled=row["foil"],echo=row["echo"]*ok,
                    rating_changed=diff,gained=int(ok>full["natural",j,p]),lost=int(ok<full["natural",j,p])))
            visits.extend(group)
            assert len(group)==24
            table.append(dict(seed=i,arm=a,n=len(group),
               **{k:sum(v[k]for v in group)for k in (*KEYS,"finished","mentions","misled","echo","rating_changed","gained","lost")},
               wording=sum(full[a,j,"select"]*full[a,j,"recast"]for j in range(12)),
               goals=sum(full[a,j,p]*full[a,j^1,p]for j in range(0,12,2)for p in ("select","recast")),
               tools=sum(full[a,j,p]*full[a,j^2,p]for j in range(12)if not j&2 for p in ("select","recast"))))
    return dict(grade=ratings,readings=visits,quality=table)


if __name__=="__main__":
    t=rate()
    assert t["grade"]
    for k,v in t.items():
        for j in range(0,len(v),480):output(f"foredeck_{k}_{j//480+1:03d}.csv",v[j:j+480])
        assert list(rows(k,"foredeck"))==v
    for x in t["quality"]:print("FOREDECK",x["seed"],x["arm"],x["finished"],x["goals"])
