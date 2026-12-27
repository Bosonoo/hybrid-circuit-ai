"""Retally the original and moving copy without any model files."""
import csv,sys
from pathlib import Path
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_crosstown_public import table as original
import grover_cases as c


def table(name):
    for p in sorted((Path(__file__).parent/"metrics").glob("crosstownr_"+name+"_???.csv")):
        with p.open(encoding="utf8",newline="")as f:
            for x in csv.DictReader(f):
                yield {k:int(v)if len(v)<18 and v.lstrip("-").isdigit()else v for k,v in x.items()}


def check():
    key=lambda v:(v["seed"],v["arm"])
    starts={key(q):q for q in original("fits")}
    old={(key(q),q["step"]):q for q in original("course")}
    jobs={key(q):q for q in table("trajectory")}
    course=defaultdict(list)
    for z in table("series"):
        label=key(z)
        actual=old[label,z["step"]]
        assert actual["practice"]==z["old_train"]and actual["monitor"]==z["old"]
        if z["step"]<=24000:
            assert z["old"]==z["monitor"]and z["old_train"]==z["practice"]
        course[label].append(z)
    assert set(course)==set(jobs)
    seen={key(q):q for q in table("change")}
    writers={key(q):q for q in table("writers")}
    replies={(key(q),q["form"]):q for q in table("wording")}
    assert set(writers)==set(seen)<=set(jobs)and len(replies)==4*len(seen)
    for k,rec in jobs.items():
        curve=course[k]
        assert [r["step"]for r in curve]==list(range(0,32001,25))
        assert rec["source"]==starts[k]["trial"]and rec["unchanged"]==starts[k]["whole"]!=rec["whole"]
        assert rec["steps"]==8000 and rec["matches"]==320
        assert abs(float(rec["alpha"])-(1.-2.**(-1./8.)))<1.e-14
        n=sum(q["practice"]>=297 and q["monitor"]>=104 for q in curve[-320:])
        m=sum(q["old_train"]>=297 and q["old"]>=104 for q in curve[-320:])
        print("CROSSTOWNR",*k,"joint out of 320",m,n)
        if k not in seen:continue
        assert writers[k]["whole"]==rec["whole"]
        assert all(0<=replies[k,j]["complete"]<=replies[k,j]["ended"]<=114 for j in range(4))
        result=c.measure(curve,replies[k,0]["raw"])
        assert all(seen[k][a]==v for a,v in result.items())
        cells=[q for q in table("items")if key(q)==k]
        assert len(cells)==24
        for col in ("form","cause","both","unsolicited","long","stated"):
            assert writers[k][col]==sum(v[col]for v in cells)
        assert writers[k]["form_cause"]==sum(v["form"]*v["cause"]for v in cells)
        assert writers[k]["integrated"]==int(k[1]=="open"and result["delayed"]and
               writers[k]["held"]and writers[k]["creative_gain"])
        print("CROSSTOWNR",*k,"independent",result["reserved"],"delayed",result["delayed"])


if __name__=="__main__":check()
