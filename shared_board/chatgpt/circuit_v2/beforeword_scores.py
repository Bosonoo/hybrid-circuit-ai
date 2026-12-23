"""Recover public paired first-piece scores. No parsing of private prose."""
from collections import defaultdict
from pathlib import Path
import math
import statistics
import os
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report

ARMS=("base","linked","permuted","exchange","role","repeat")
SEEDS=1,2,3
FAMILIES=("barebriefbase","onceballadlarge","bareequalres")
FORMS=("common","novel")


def data(t,a,i):
    root=Path("v2beforeword"+a+str(i))
    cross=Path("v2beforewordcross"+a+str(i))
    if (report.DATA/cross/"replay.json").is_file():
        assert not (report.DATA/root/"replay.json").exists()
        root=cross
    if not (report.DATA/root/"replay.json").is_file():return
    exam=report.read(root/"exam.json")
    back=report.read(root/"replay.json")
    proof=exam["proof"]
    assert proof==back["proof"] and proof["actor"]==a and proof["seed"]==i
    assert proof["arms"]==list(ARMS) and len(proof["starts"])==12
    matched=proof.get("matched",True)
    assert matched==(root!=cross)
    key=dict(actor=a,seed=i,matched=int(matched))
    rootfit=Path("v2cuebookr"+a+str(i))
    fit=report.read(rootfit/"training.json")
    assert proof["training"]==report.FILES[(rootfit/"training.json").as_posix()]
    assert proof["settings"]==fit["settings"]
    settings=report.read(rootfit/"settings.json")
    assert proof["settings"]==report.FILES[(rootfit/"settings.json").as_posix()]
    assert (proof["reader"]==settings["reader"])==matched
    if not matched:assert proof["trained_reader"]==settings["reader"]
    previous=Path("v2cuebook"+a+str(i))
    if a=="onceballadlarge":previous=previous/"cuebook"
    earlier=report.read(previous/"exam.json")["proof"]
    assert proof["prior"]==report.FILES[(previous/"exam.json").as_posix()]
    assert proof["author"]==earlier["start"]
    for method in ("linked","permuted"):
        m=fit["records"][method]
        port=proof.get("portable",{}).get(method)
        if port is None:
            assert a!="onceballadlarge"
            port=dict(local_initial=m["first"],fit_initial=m["first"],final=m["last"])
        assert (port["fit_initial"],port["final"])==(m["first"],m["last"])
        t["weights"].append(dict(**key,arm=method,**port,
                             differed=int(port["fit_initial"]!=port["local_initial"])))
    group=defaultdict(list)
    for name,stamp in proof["panels"].items():
        panel=report.read(root/name)
        assert stamp==report.FILES[(root/name).as_posix()] and len(panel["rows"])==12
        assert panel["source"]==earlier["results"]["learned"][name]
        t["inputs"].append(dict(**key,section=name[:-5],same=panel["same_start"],
                            source=panel["source"],start=panel["start"],receipt=stamp))
        for row in panel["rows"]:
            ref={k:row[k]for k in ("form","d","j")}
            assert name=="%s_%d_%d.json"%(row["form"],row["d"],row["j"]//12)
            meta={k:v for k,v in row.items()if k not in ("results","good","bad")}
            for k in ("good","bad"):
                assert len(row[k])<=2
                for j in range(2):
                    meta[k+str(j)]=(row[k]+[-1,-1])[j]
            t["cases"].append(dict(**key,**meta))
            group[row["form"]].append(row)
            out=row["results"]
            assert (not out)==(not row["eligible"])
            if not out:continue
            assert set(out)==set(ARMS) and out["repeat"]==out["linked"]
            for arm in ARMS:
                e=out[arm]
                assert math.isfinite(e["gap"]) and 0<e["both"]<=1.00000001
                assert e["result"]==(1 if abs(e["gap"])<=1.e-6 else int(e["gap"]>0)*2)
                assert e["allowed"]==(e["winner"] in row["good"])
                t["read"].append(dict(**key,**ref,arm=arm,**e))
    assert set(group)==set(FORMS)
    exam_id=report.FILES[(root/"exam.json").as_posix()]
    t["authors"].append(dict(**key,training=proof["training"],reader=proof["reader"],
            author=proof["author"],deck=proof["deck"],origin=proof["prior"],exam=exam_id,
            replay=report.FILES[(root/"replay.json").as_posix()],seconds=exam["seconds"],again=back["seconds"]))
    for form,rows in group.items():
        assert len(rows)==len({(r["j"],r["d"])for r in rows})==96
        chosen=[r["results"] for r in rows if r["eligible"]]
        n=len(chosen)
        score={k:sum(v[k]["result"] for v in chosen) for k in ARMS}
        median=lambda seq:statistics.median(seq)if n else 0
        gap=median([r["linked"]["gap"]-r["exchange"]["gap"]for r in chosen])
        gain=score["linked"]-max(score["base"],score["permuted"])
        effect=score["linked"]-score["exchange"]
        shift=abs(score["linked"]-score["role"])
        ok=(n>=16 and score["linked"]*100>=130*n and 100*gain>=20*n and
            gap>=.5 and 100*effect>=30*n and 100*shift<=20*n)
        for k in ARMS:
            t["effect"].append(dict(**key,form=form,arm=k,n=n,points2=score[k],
                improved=sum(v["linked"]["result"]>v[k]["result"]for v in chosen),
                spoiled=sum(v["linked"]["result"]<v[k]["result"]for v in chosen),
                median_gap=median([v[k]["gap"]for v in chosen]),
                median_mass=median([v[k]["both"]for v in chosen]),
                absolute=sum(v[k]["allowed"]for v in chosen)))
        count=lambda field:sum(v[field]for v in rows)
        t["panels"].append(dict(**key,form=form,eligible=n,any=count("present"),
             ambiguity=count("ambiguous"),site=sum(int(z["site"]>=0)for z in rows),
             overlap=sum(r["shared"]>0 for r in rows),seen=count("seen"),mismatch=count("mismatches"),
             prefix_diverged=sum(0<=z["first_disagreement"]<z["site"] for z in rows),
             **score,gap=gap,gain2=gain,causal2=effect,occupation2=shift,distribution=int(ok),passed=int(ok and matched)))


def emit():
    t=defaultdict(list)
    for i in SEEDS:
        for a in FAMILIES:data(t,a,i)
    for k,v in t.items():
        for j in range(0,len(v),1400):
            report.output("beforeword_%s_%02d.csv"%(k,1+j//1400),v[j:j+1400])
    print("BEFOREWORD",{k:len(rows)for k,rows in t.items()})


if __name__=="__main__":emit()
