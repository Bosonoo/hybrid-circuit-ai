"""Independent numeric checks of frozen story and discussion trajectories."""
from pathlib import Path
import sys,collections,csv
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_crosstown_public import table as home_table


def rows(name):
    for f in sorted((Path(__file__).parent/"metrics").glob("wayside_"+name+"_???.csv")):
        with f.open(encoding="utf-8")as h:
            for r in csv.DictReader(h):
                yield {k:int(v)if v.isdigit()and len(v)<16 else v for k,v in r.items()}


def check():
    stages=(0,100,4000,8000,16000,24000,32000)
    key=lambda v:(v["seed"],v["arm"])
    proposals={}
    exams=list(rows("writers"))
    assert len(exams)==len(set(map(key,exams)))
    for fit in exams:
        assert fit["exam"]==fit["repeat"]
        assert all(len(fit[k])==64 for k in ("exam","course","source","code","reader"))
    pieces=collections.defaultdict(list)
    for item in rows("cases"):
        pieces[key(item),item["step"]].append(item)
    historic={(key(z),z["step"]):z for z in home_table("course")}
    timelines=collections.defaultdict(dict)
    for row in rows("stages"):
        s=key(row)
        at=row["step"]
        assert at in stages and at not in timelines[s]
        arr=pieces[s,at]
        assert len(arr)==24 and len({(v["j"],v["swap"])for v in arr})==24
        lens=sorted(v["words"]for v in arr)
        assert sum(lens[11:13])==row["median_x2"]and lens[-1]==row["maximum"]
        for name in ("form","cause","both","ended","stated","unsolicited","write","discuss","long"):
            assert row[name]==sum(v[name]for v in arr)
        assert row["form_cause"]==sum(v["form"]*v["cause"]for v in arr)
        for v in arr:
            assert v["both"]==v["write"]*v["discuss"]
        for name in ("practice","monitor"):assert row[name]==historic[s,at][name]
        timelines[s][at]=row
    assert set(timelines)==set(map(key,exams))
    agree=collections.defaultdict(list)
    for v in rows("agreement"):
        pair=key(v)
        assert v["step"] in (0,32000)and pair in timelines
        assert (v["a"]==v["b"])==bool(v["same"])
        agree[pair,v["step"]].append(v["same"])
    for k,z in agree.items():assert len(z)==192
    for k,clock in timelines.items():
        assert sorted(clock)==list(stages)
        start=clock[100]
        out=clock[32000]
        growth=int(out["form_cause"]>=start["form_cause"]+3 and out["both"]>=start["both"]+2
             and out["stated"]>=start["stated"]-1 and out["unsolicited"]<=start["unsolicited"]+1)
        proposals[k]=growth
        print("WAYSIDE",*k,"gain",growth,"same emissions",[(s,sum(agree[k,s])) for s in (0,32000)if (k,s)in agree])
    assert len(pieces)==len(exams)*7


if __name__=="__main__":check()
