"""CROSSDECK. Recompute denominators from DEEDBOOK, no story text or data needed."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent/"metrics"


def read(name):
    rows=[]
    for path in sorted(ROOT.glob(name+"_*.csv")):
        with path.open(encoding="utf8",newline="") as f:
            rows.extend(csv.DictReader(f))
    return rows


def check():
    spans=read("crossdeck_spans")
    whole=read("crossdeck_stories")
    items=[r for r in read("deedbook_stories")if r["arm"]=="pair"]
    assert len(whole)==4 and len(spans)==60 and len(items)==48
    forms=("lesson_next","writer_own","writer_next")
    series={}
    for i in (0,1,2,3):
        stories=[r for r in items if not i or int(r["seed"])==i]
        tab,=[r for r in whole if int(r["seed"])==i]
        assert len(stories)==int(tab["cases"])==16*(1 if i else 3)
        assert int(tab["sentences"])==sum(int(r["lines"])for r in stories)
        assert int(tab["stories"])==sum(int(r["submitted"])for r in stories)
        assert int(tab["unique"])<=int(tab["stories"])and int(tab["whole"])==0
        assert int(tab["all_decks"])+int(tab["only_own"])<=int(tab["sentences"])
        for f in forms:
            prev=10**9
            for n in range(1,6):
                row,=[r for r in spans if (int(r["seed"]),r["form"],int(r["n"]))==(i,f,n)]
                count=int(row["total"])
                assert 0<=int(row["common"])<=int(row["hits"])<=count<=prev
                assert 0<=int(row["unique_hits"])<=min(int(row["distinct"]),int(row["hits"]))
                if f!="lesson_next":
                    assert count==sum(max(0,int(r["lines"])-n+1)for r in stories)
                elif n==2:
                    assert prev-count==3584*int(tab["learners"])
                prev=count
                series[i,f,n]=row
    for f in forms:
        for n in range(1,6):
            for key in ("hits","total","common"):
                assert int(series[0,f,n][key])==sum(int(series[i,f,n][key])for i in (1,2,3))
    print("CROSSDECK",len(items),"requests",len(spans),"conditions")


if __name__=="__main__":check()
