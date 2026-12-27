"""VOUCH. Collect verified original counts and name-swapped probes."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import vouch_counts as tally
from vouch_run import (place,sha,pin,read,DECK,rows,scripts)
from report import output


def report(home):
    runs=[]
    items=[]
    for i in (1,2,3):
        d=place(home,i)
        r,=[z for z in rows("runs","nameplate")if z["seed"]==i and z["arm"]=="vary"]
        old=read(d/"exam.json")
        new=read(d/"repeat.json")
        p=old["proof"]
        assert p==new["proof"]and p["parent"]==pin(r)and p["seed"]==i
        assert pin(p)==new["stamp"]==old["stamp"]
        assert p["scripts"]==scripts()and p["deck"]==DECK
        items.extend(p["items"])
        runs.append(dict(seed=i,exam=old["stamp"],replay=sha(d/"repeat.json"),items=pin(p["items"]),
             parent=p["parent"],deck=p["deck"],roots=p["roots"],scripts=pin(p["scripts"]),
             ms=round(old["seconds"]*1000),repeat_ms=round(new["seconds"]*1000)))
    results=tally.total(runs,items)
    for k,v in dict(runs=runs,items=items,**results).items():
        for j in range(0,len(v),384):output(f"vouch_{k}_{j//384+1:03d}.csv",v[j:j+384])
    tally.verify()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    report(Path(sys.argv[1]))
