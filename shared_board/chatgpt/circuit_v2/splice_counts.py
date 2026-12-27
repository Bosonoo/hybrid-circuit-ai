"""SPLICE. Recount anonymous public decisions and sparse matched-prefix records."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from loom_counts import rows,buckets
from splice_cases import KINDS,PIN,SITES,deck,pin
from statistics import median

STUDY="splice"
BITS=("free_story","fact","opposite","verb_ok","outcome","ever","h12","earlier",
      "before","problem","same_problem","same_winner","empty","bad","held")
CONT=("tv","stop","entropy","own","lead","margin","verb","rival","last","before")
COMPARE=("both","base","address","word","donor")


def total(runs,items,marks):
    assert pin(deck())==PIN and runs
    acc=[]
    tabs=[]
    deltas=[]
    observed=buckets(items,"seed","mode")
    places=buckets(marks,"seed","mode","site")
    ref=buckets(rows("writers","bookcloth"),"seed","arm")
    archive=buckets(rows("answers","bookcloth"),"seed","arm","mode")
    assert len(runs)*len(KINDS)==len(observed)
    for r in runs:
        i=r["seed"]
        key=ref[i,"rc"][0]
        assert key["model"]==r["model"]and key["exam"]==r["source"]
        assert r["cases"]==PIN and pin([v for v in items if v["seed"]==i])==r["answers"]
        assert pin([v for v in marks if v["seed"]==i])==r["landmarks"]
        full=observed[i,"both"]
        assert [v["free"]for v in full]==[v["story_text"]for v in archive[i,"rc","both"]]
        for mode in KINDS:
            xs=observed[i,mode]
            assert len(xs)==48 and [v["j"]for v in xs]==list(range(48))
            assert [v["history"]for v in xs]==[v["history"]for v in full]
            assert not any(v["earlier"] for v in xs)
            if mode in ("both","sham"):
                assert all(v["same_winner"]and not v["h12"]and not v["ever"]for v in xs)
                assert [dict(v,mode="both")for v in xs]==full
            assert all(v["flip"]==v["first"]for v in xs)
            keys=dict(seed=i,mode=mode)
            signs=dict(repair=sum(a["free_story"]>b["free_story"]for a,b in zip(full,xs)),
                       spoil=sum(a["free_story"]<b["free_story"]for a,b in zip(full,xs)))
            acc.append(dict(**keys,**{k:sum(x[k]for x in xs)for k in BITS},**signs,
                med_drive=round(median(v["delta"]for v in xs)),
                noun=sum(v["noun_ok"]for v in xs),wins=sum(v["noun_win"]for v in xs)))
            for site in SITES:
                group=places[i,mode,site]
                if not group:continue
                assert len(group)==len(places[i,"both",site])
                assert len({row["j"]for row in group})==len(group)
                assert all(f["before"]==0 for f in group)
                tabs.append(dict(**keys,site=site,n=len(group),moved=sum(v["shift"]for v in group),
                    **{k:round(median(v[k]for v in group))for k in CONT}))
                if mode=="both":continue
                pairs=list(zip(places[i,"both",site],group,strict=True))
                assert all(a["j"]==b["j"]and a["at"]==b["at"]for a,b in pairs)
                dif=[a["margin"]-b["margin"]for a,b in pairs]
                deltas.append(dict(**keys,site=site,n=len(pairs),gain=round(median(dif)),
                    better=sum(v>0 for v in dif),worse=sum(v<0 for v in dif),
                    up=sum(a["margin"]>0 and b["margin"]<=0 for a,b in pairs),
                    down=sum(a["margin"]<=0 and b["margin"]>0 for a,b in pairs)))
    return dict(summary=acc,sites=tabs,changes=deltas)


def verify():
    t=total(*[list(rows(k,STUDY))for k in ("runs","items","marks")])
    for k,v in t.items():assert list(rows(k,STUDY))==v
    print("SPLICE",len(t["summary"]),"condition rows")
    for r in t["summary"]:
        if r["mode"]=="base":print(r)


if __name__=="__main__":verify()
