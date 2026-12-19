"""Aggregate controlled delay, free production and paired likelihood separately."""
from hashlib import sha256
from pathlib import Path
import math
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from carry_cases import LAGS,PARENTS,REVISED,N,EPS,label


def scored(r):
    a,b=r["logp"]
    assert all(x<=0 and math.isfinite(x) for vals in (a,b) for x in vals)
    delta=(a[0]-a[1]+b[0]-b[1])*.5
    assert abs(r["delta"]-delta)<1e-10
    assert all(x["exact"] in (0,1) and 0<=x["exact"]<=x["ended"]<=1 for x in r["answers"])
    n=sum(x["exact"] for x in r["answers"])
    assert len(r["answers"])==2
    return dict(story=int(r["pair"]<6),index=r["pair"],mode=r["mode"],delay=r["lag"],
                free=n,exact=int(n==2),margin=delta,rank=int(delta>EPS),inverse=int(delta< -EPS),
                both_preferred=int(a[0]>a[1]+EPS and b[0]>b[1]+EPS),
                stopped=sum(x["ended"] for x in r["answers"]),other_gap=r["other"],link_gap=r["links"],
                own0=a[0],wrong0=a[1],own1=b[0],wrong1=b[1],trace0=r["answers"][0]["digest"],
                trace1=r["answers"][1]["digest"])


def panel(doc):
    modes=["live","reset","repeat"]+(["zero","swap"] if doc["has_bank"] else [])
    expected={(l,m,j) for l in LAGS for m in modes for j in range(N//2)}
    rows=[scored(r) for r in doc["rows"]]
    assert len(rows)==len(expected)
    index={(r["delay"],r["mode"],r["index"]):r for r in rows}
    assert set(index)==expected
    if doc["fixed"]:
        assert all(r["link_gap"]==index[0,"live",r["index"]]["link_gap"] for r in rows)
    total=[]
    for lag in LAGS:
        for mode in modes:
            batch=[index[lag,mode,i] for i in range(N//2)]
            if mode=="reset":
                assert all(abs(x["margin"])<EPS and x["trace0"]==x["trace1"] for x in batch)
            if mode=="repeat":
                assert all(x["margin"]==index[0,mode,x["index"]]["margin"] for x in batch)
            counts={k:sum(x[k] for x in batch) for k in ("free","exact","rank","inverse","both_preferred","stopped")}
            changed=None
            if mode=="live" and "swap" in modes:
                changed=sum(x["rank"]*index[lag,"swap",j]["inverse"] for j,x in enumerate(batch))
            total.append(dict(delay=lag,mode=mode,**counts,pairs=N//2,switches=changed,
                              story_free=sum(x["free"] for x in batch if x["story"]),
                              mean_margin=sum(x["margin"] for x in batch)/len(batch),
                              max_other=max(x["other_gap"] for x in batch),
                              max_link=max(x["link_gap"] for x in batch)))
    live=[r for r in total if r["mode"]=="live"]
    end=live[-1]
    check=dict(minimum=min(x["free"] for x in live),min_pairs=min(x["exact"] for x in live),
               steady=sum(all(index[lag,"live",j]["exact"] for lag in LAGS) for j in range(N//2)),
               positives=end["rank"],both=end["both_preferred"],switches=end["switches"],
               spontaneous=end["exact"]>=8,access=end["rank"]>=10 and end["switches"]>=8 if doc["has_bank"] else None)
    check["passed"]=check["minimum"]>=18 and check["min_pairs"]>=8
    return rows,total,check


def emit():
    details=[]
    totals=[]
    verdicts=[]
    for tuned,group in ((False,PARENTS),(True,REVISED)):
        for seed in (1,2,3):
            for arm in group:
                name=arm+str(seed)
                path=Path("v2carry"+("tuned" if tuned else "parent")+name)/"score.json"
                if not (report.DATA/path).exists():
                    continue
                doc=report.read(path)
                assert doc["name"]==name and doc["seed"]==seed and doc["updated"]==tuned
                assert doc["test"]==label()
                for script,code in doc["code"].items():
                    assert code==sha256(Path(__file__).with_name(script+".py").read_bytes()).hexdigest()
                if tuned:
                    parent=report.read(Path("v2galleytune"+name)/"result.json")
                    assert doc["weights"]==parent["sha256"]
                else:
                    file,=report.DATA.glob("v2workspace*/"+name+".f32")
                    stats=report.read(file.with_suffix(".json").relative_to(report.DATA))
                    assert doc["weights"]==stats["progress"][-1]["sha256"]
                p,t,v=panel(doc)
                meta=dict(run=name,revised=tuned,seed=seed)
                details.extend(dict(**meta,**i) for i in p)
                totals.extend(dict(**meta,**i) for i in t)
                verdicts.append(dict(**meta,**v,seconds=doc["elapsed"],persistent=doc["fixed"],test=label(),
                                     weights=doc["weights"],noise=doc["noise_sha256"]))
    for key,rows in (("pairs",details),("effects",totals),("gates",verdicts)):
        if key=="pairs":
            for seed in (1,2,3):
                part=[r for r in rows if r["seed"]==seed]
                if part:
                    suffix="" if seed==1 else "_"+str(seed)
                    report.output("carry_pairs"+suffix+".csv",part)
        elif rows:
            report.output("carry_"+key+".csv",rows)
    print("CARRY",len(verdicts),"fits,",sum(x["passed"] for x in verdicts),"free passes")


if __name__=="__main__":
    emit()
