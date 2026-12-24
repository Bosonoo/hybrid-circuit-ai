"""RINGREAD. Aggregates and categorical choices for public regrading."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import ringread_run as u
from test_ringread_public import grade,layouts


def emit():
    t=defaultdict(list)
    for a in u.c.MODES:
        for i in (1,2,3):
            d=u.site(Path(),i,a)
            original=u.r.site(report.DATA,i,a)
            if not(report.DATA/d/"exam.json").exists():continue
            first=report.read(d/"exam.json")
            trial=first["proof"]
            assert (trial["seed"],trial["arm"])==(i,a)
            assert trial["aligned"]==u.c.seal(layouts())
            assert trial["finish"]==u.r.sha(original/"check.json")
            for k,h in trial["code"].items():assert u.r.sha(Path(__file__).with_name(k+".py"))==h
            valid=(report.DATA/d/"repeat.json").exists()
            after=report.read(d/"repeat.json")if valid else None
            t["fits"].append(dict(seed=i,arm=a,checked=int(valid),source=trial["finish"],
                    exam=u.r.sha(report.DATA/d/"exam.json"),again=u.r.sha(report.DATA/d/"repeat.json")if valid else "pending",
                    layout=trial["aligned"],program=u.c.seal(trial["code"]),seconds=first["seconds"],
                    reverse=after["seconds"]if valid else -1))
            if valid:
                assert after["proof"]==trial
                for q in trial["samples"]:
                    k=dict(arm=a,seed=i,step=q["step"])
                    t["profiles"].append(dict(**k,model=q["model"],**q["features"]))
                    for row in q["rows"]:t["exchanges"].append(dict(**k,**row))
    grade(t)
    for k,rows in t.items():
        for j in range(0,len(rows),800):
            report.output(f"ringread_{k}_{j//800+1:03d}.csv",rows[j:j+800])
    print("RINGREAD",len(t["profiles"]),t["decisions"])
