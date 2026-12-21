"""METER. Recount saved provisional replies without consulting an answer key anew."""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import mean
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from notepad_cases import sig

FEATURES=("least","energy","probability","entropy")
PANELS=("held","reuse")
DECKS=("primary","practice")
FAMILIES=("barebriefbase","bareequalres","onceballadlarge")


def vote(a,b):
    if abs(a-b)<=1e-6:
        return .5
    return float(a>b)


def stats(p):
    a=p["direct"]
    assert 1<=a["pieces"]<=12
    assert len(p["strength"])==12
    return dict(least=a["least"],energy=mean(p["strength"]),
                probability=a["mean"],entropy=-a["entropy"])


def recount(t,tag,d):
    assert len(d["queue"])==len(d["probes"])==24
    found=[]
    for m in d["pairs"]:
        j,k=m["a"],m["b"]
        x,y=d["probes"][j],d["probes"][k]
        a,b=d["queue"][j],d["queue"][k]
        assert sig(x)==a["probe"] and sig(y)==b["probe"]
        assert a["eligible"]==b["eligible"]==1 and x["image"]==y["image"]==a["image"]==b["image"]
        assert x["direct"]["exact"]==a["direct"]==1 and y["direct"]["exact"]==b["direct"]==0
        assert y["offered"]["exact"]==b["offered"]==1
        sx,sy=stats(x),stats(y)
        votes={r:vote(sx[r],sy[r]) for r in FEATURES}
        row=dict(**tag,known=j,miss=k,common=int(a["pieces"]==b["pieces"]),
            known_stop=x["direct"]["stop"],miss_stop=y["direct"]["stop"],
            choice=int(x["choice"]==1 and y["choice"]==3),
            swapped=int(m["swap_a"]==3 and m["swap_b"]==1),
            both_file=int(x["choice"]==y["choice"]==3),both_chat=int(x["choice"]==y["choice"]==1),
            both_over95=int(min(sx["least"],sy["least"])>=.95),**votes,
            **{"known_"+r:sx[r] for r in FEATURES},**{"miss_"+r:sy[r] for r in FEATURES})
        t["pairs"].append(row)
        found.append(row)
    return found


def summarize(rows):
    z=[r for r in rows if r["common"]]
    values={k:mean(r[k] for r in rows) if rows else -1 for k in FEATURES}
    counts={k:sum(r[k] for r in rows) for k in ("choice","both_file","both_chat","both_over95")}
    return dict(n=len(rows),**values,delta=values["least"]-values["energy"],
                same=len(z),same_least=mean(r["least"] for r in z) if z else -1,**counts,
                tied=sum(r["least"]==.5 for r in rows))


def examine(t,k,i):
    path=Path("v2selfreadr"+k+str(i))
    if not (report.DATA/path/"settings.json").exists():
        return
    config=report.read(path/"settings.json")
    assert config["primary"]==12
    meta=dict(arm=k,seed=i)
    papers=defaultdict(list)
    totals=defaultdict(int)
    proofs={}
    for panel in PANELS:
        for q in range(20):
            key=panel+str(q)
            source=path/key/"result.json"
            if not (report.DATA/source).exists():
                continue
            data=report.read(source)
            assert data["setup"]==sig(config)
            proofs[key]=sha256((report.DATA/source).read_bytes()).hexdigest()
            deck=DECKS[int(q>=12)]
            group=dict(**meta,panel=panel,deck=deck)
            rows=recount(t,dict(**group,question=q),data)
            papers[panel,deck].extend(rows)
            totals[panel,deck]+=1
            t["queries"].append(dict(**group,question=q,source=proofs[key],**summarize(rows)))
    if (report.DATA/path/"result.json").is_file():
        assert report.read(path/"result.json")==dict(setup=sig(config),proofs=proofs)
    for n,deck in zip((12,8),DECKS):
        merged=[]
        stable=0
        for p in PANELS:
            rows=papers[p,deck]
            score=summarize(rows)
            t["panels"].append(dict(**meta,panel=p,deck=deck,questions=totals[p,deck],**score))
            stable+=int(score["n"]>=6 and score["least"]>=.75)
            merged+=rows
        if not all(totals[p,deck]==n for p in PANELS):
            continue
        u=summarize(merged)
        better=u["delta"]>=.1-1e-12
        primary=deck=="primary"
        t["decisions"].append(dict(**meta,deck=deck,**u,stable=stable,
                 passed=int(primary and stable==2 and better and u["same"]>=6 and u["same_least"]>=.70),
                 forecast=int(primary and u["least"]>=.75 and better and 4*u["choice"]<=u["n"])))


def emit():
    t=defaultdict(list)
    for a in FAMILIES:
        for i in (1,2,3):
            examine(t,a,i)
    for k,rows in t.items():
        for j in range(0,len(rows),850):
            report.output("meter_"+k+"_%02d.csv"%(1+j//850),rows[j:j+850])
    print("METER",len(t["pairs"]),len(t["decisions"]))


if __name__=="__main__":
    emit()
