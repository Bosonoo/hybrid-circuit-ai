"""Publish only scalar decisions, log probabilities and proof digests."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from partition_run import (folder,setup,recall,reference,pin,match,cases,code,ROOT,PAN,MODES)
from report import output
import partition_counts as public


def collect(h,i):
    d=folder(h,i)
    one,two=[recall(d,p)for p in ("exam","repeat")]
    r=one["proof"]
    q=reference(h,i)
    assert r==two["proof"]and max(one["seconds"],two["seconds"])<=5400
    assert r["seed"]==i and r["reference"]==pin(q) and r["actors"]==pin(q["config"]["models"])
    match(r,q["panels"][PAN])
    assert public.MODES==MODES
    items=[row for a in cases.ARMS for p in MODES for row in public.table(i,a,p,r["positions"][a][p])]
    run=dict(seed=i,source=r["reference"],actors=r["actors"],code=pin(code()),exam=one["digest"],repeat=two["digest"],
        features=r["features"],inputs=r["input"],segments=r["boundaries"],items=pin(items),charge=0,
        cov_error=max(v["discrepancy"]for v in r["checks"].values()),log_error=max(v["gap"]for v in r["checks"].values()),
        exam_ms=round(one["seconds"]*1000),repeat_ms=round(two["seconds"]*1000))
    return run,items


def report(h):
    table=dict(runs=[],items=[])
    for i in (1,2,3):
        d=h/ROOT/str(i)
        if not (d/"repeat.json").is_file():continue
        run,items=collect(h,i)
        table["runs"].append(run)
        table["items"].extend(items)
    assert table["runs"]
    table.update(public.total(**table))
    for k,v in table.items():
        n=108 if k=="items"else 512
        for j in range(0,len(v),n):output(f"partition_{k}_{j//n+1:03d}.csv",v[j:j+n])
    public.verify()


if __name__=="__main__":
    setup()
    report(Path(sys.argv[1]))
