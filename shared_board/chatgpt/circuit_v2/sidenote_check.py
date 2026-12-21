"""Recount all SIDENOTE aggregates using only public CSVs and the standard library."""
import csv
from collections import Counter,defaultdict
from pathlib import Path

METRICS=Path(__file__).resolve().parent/"metrics"
WINDOWS=("whole","opening","ending","head200","tail200")
FIELDS=("exact","wrong","agree","excluded","eligible")


def table(filename):
    for p in sorted(METRICS.glob(filename)):
        with p.open(encoding="utf-8",newline="") as f:
            yield from csv.DictReader(f)


def key(r):
    return r["arm"],int(r["seed"]),r["course"],r["task"]


def summary(rows):
    totals=Counter()
    for r in rows:
        totals["n"]+=1
        for field in FIELDS:
            totals[field]+=int(r[field])
        for field in WINDOWS:
            choice=int(r[field])
            assert -1<=choice<=3
            for i,lbl in enumerate(("neither","own","other","both")):
                totals[field+"_"+lbl]+=int(choice==i)
            totals[field+"_n"]+=int(choice!=-1)
    totals["above"]=int(totals["ending_own"]>totals["ending_other"])
    return dict(totals)


def check():
    hashes={key(r):r["source"] for r in table("draftmark_panels.csv")}
    allrows=list(table("sidenote_cases_*.csv"))
    index={(key(r),int(r["j"]),r["path"]):r for r in allrows}
    assert len(hashes)==240 and len(allrows)==len(index)==len(hashes)*36
    whole,subset=defaultdict(list),defaultdict(list)
    for (p,j,path),r in index.items():
        assert p in hashes and path in ("change","sham","agree") and 0<=j<12
        twin=index[p,j^1,path]
        assert r["partner"]==twin["nwords"]
        n=min(int(r["nwords"]),int(r["partner"]))
        assert int(r["span"])==min(n,100)
        assert int(r["eligible"])+int(r["excluded"])==int(r["wrong"])
        assert int(r["exact"])+int(r["wrong"])<=1
        for k in WINDOWS:
            available=(n>=200 if k.endswith("200") else True if k=="whole" else n>0)
            assert (int(r[k])>=0)==(available and r["eligible"]=="1")
        if path=="agree":
            a,b=index[p,j,"change"],index[p,j,"sham"]
            if r["eligible"]=="1":
                assert a["eligible"]==b["eligible"]==a["agree"]==b["agree"]=="1"
                assert all(r[k]==a[k]==b[k] for k in WINDOWS)
        whole[p,path].append(r)
        subset[(*p[:3],p[3].removeprefix("x")),path].append(r)
    for file,groups,kind,count in (("panels",whole,"task",12),("totals",subset,"request",24)):
        pending=dict(groups)
        for r in table("sidenote_"+file+".csv"):
            group=key(dict(r,task=r[kind]))
            rows=pending.pop((group,r["path"]))
            assert len(rows)==count
            if file=="panels":
                assert r["source"]==hashes[group]
            assert all(r[k]==str(v) for k,v in summary(rows).items())
        assert not pending
    for path in ("change","sham","agree"):
        out=summary([r for r in allrows if r["path"]==path])
        print(path," | ".join(k+" "+str(out[k]) for k in
              ("n","wrong","eligible","ending_own","ending_other","ending_both","ending_neither")))
        if path=="agree":
            print("Both lengths at least 200",out["head200_n"],"first 100",out["head200_own"],
                  out["head200_other"],"last 100",out["tail200_own"],out["tail200_other"])
        runs=[summary(subset[("onceballadlarge",i,"hinge_plain","long"),path]) for i in (1,2,3)]
        print("Prediction comparison",[(x["ending_own"],x["ending_other"]) for x in runs],
              "seeds above",sum(x["above"] for x in runs))
    print(len(hashes),"panels",len(index),"rows",len(subset),"summaries checked")


if __name__=="__main__":
    check()
