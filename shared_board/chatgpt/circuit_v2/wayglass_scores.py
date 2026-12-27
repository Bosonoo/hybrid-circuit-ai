"""Collect WAYGLASS sealed trials. No model loading for the public replay."""
from pathlib import Path
import os,hashlib,json,sys,csv,math
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report,grover_cases as c
HERE=Path(__file__).resolve().parent
MODES=("split","cross")


def existing(name):
    for f in sorted((HERE/"metrics").glob("grover_"+name+"_???.csv")):
        with f.open(encoding="utf8")as h:yield from csv.DictReader(h)


def recount(records,raw):
    lookup={(int(v["seed"]),v["arm"]):v for v in existing("results")}
    for row in raw:
        i,f,a=row["seed"],row["family"],row["arm"]
        selected=[x for x in records if(x["seed"],x["family"],x["arm"])==(i,f,a)]
        assert [x["step"]for x in selected]==list(range(0,c.TOTAL+1,25))
        assert len(selected)==1281 and len(row["again"])==len(row["restart"])==64
        labels=c.labels(f)
        def check_score(txt,ys,n):
            items=[c.SYMBOLS.index(k)for k in txt if k!="."]
            assert len(items)==len(ys) and c.code(items)==txt
            assert sum(x==y for x,y in zip(items,ys,strict=True))==n
        for x in selected:
            check_score(x["practice_answers"],labels[0],x["practice"])
            check_score(x["monitor_answers"],labels[1],x["monitor"])
        check_score(row["reserved_answers"],labels[2],row["reserved"])
        z=c.measure(selected,row["reserved"])
        before=lookup[i,f]
        assert int(before["delayed"])==1
        delta=int(before["reserved"])-row["reserved"]
        yield dict(seed=i,family=f,arm=a,**z,drop=delta,**c.stability(selected,z))


def decide(rows):
    for f in ("rc","gru"):
        for a in MODES:
            cases=[r for r in rows if r["family"]==f and r["arm"]==a]
            if len(cases)!=3:continue
            assert {r["seed"]for r in cases}=={1,2,3}
            a1=min(r["practice"]for r in cases)
            d=min(r["drop"]for r in cases)
            ok=sum(r["delayed"]for r in cases)
            yield dict(family=f,arm=a,worst_fit=a1,smallest_drop=d,delayed=ok,effect=int(d>=23 and ok==0 and a1>=297))


def emit():
    table=defaultdict(list)
    lookup={(int(v["seed"]),v["arm"]):v for v in existing("fits")}
    for i in (1,2,3):
        for a in MODES:
            for f in ("rc","gru"):
                d=Path(f"v2wayglass{i}")/f/a
                if not(report.DATA/d/"check.json").exists():continue
                r=report.read(d/"check.json")
                fit=report.read(d/"fit.json")
                cfg=fit["config"]
                assert r["config"]==cfg and r["original"]==report.FILES[(d/"fit.json").as_posix()]
                assert cfg["arm"]==a and cfg["seed"]==i and cfg["family"]==f
                for k,h in cfg['scripts'].items():assert h==hashlib.sha256((HERE/(k+".py")).read_bytes()).hexdigest()
                old=lookup[i,f]
                assert old["again"]==cfg["prior"] and old["first"]==cfg["original"]
                assert int(old["parameters"])+736*(a=="split")==cfg["n"]
                assert r["replay"]==c.seal(fit["tape"])and len(fit["tape"])==10
                tag=dict(seed=i,arm=a,family=f)
                assert r["result"]==c.measure(fit["curve"],r["exam"]["reserved"])
                assert r["stability"]==c.stability(fit["curve"],r["result"])
                for j in (100,8000,16000,24000,32000):
                    snapshot=report.read(d/f"step{j}.json")
                    assert snapshot["config"]==c.seal(cfg) and snapshot["step"]==j
                    assert snapshot["curve"]==c.seal(fit["curve"][:1+j//25])
                    table["saves"].append(dict(**tag,**snapshot))
                assert len(fit["curve"])==1281 and len(fit["durations"])==1280
                table["fits"].append(dict(**{q:z for q,z in cfg.items()if q!="scripts"},code=c.seal(cfg["scripts"]),
                    **r["exam"],again=report.FILES[(d/"check.json").as_posix()],restart=r["replay"],
                    trial=r["original"],elapsed=fit["elapsed"],offset=fit["offset"],active=sum(fit["durations"])))
                table["series"].extend(dict(**tag,**v)for v in fit["curve"])
    table["results"]=list(recount(table["series"],table["fits"]))
    table["decisions"]=list(decide(table["results"]))
    for label,z in table.items():
        for j in range(0,len(z),500):report.output(f"wayglass_{label}_{1+j//500:03d}.csv",z[j:j+500])
    print("WAYGLASS",len(table["fits"]),table["decisions"])


if __name__=="__main__":emit()
