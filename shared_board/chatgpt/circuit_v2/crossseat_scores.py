"""CROSSSEAT. Public transfer counts and short categorical codes on synthetic symbols."""
from pathlib import Path
import sys
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import crossseat_run as u
from test_crossseat_public import grade


def emit():
    t=defaultdict(list)
    for a in u.c.MODES:
        for i in (1,2,3):
            d=u.place(Path(),i,a)
            if not(report.DATA/d/"exam.json").exists():continue
            m=report.read(d/"exam.json")
            v=m["proof"]
            assert v["source"]==u.r.sha(u.r.site(report.DATA,i,a)/"check.json")
            assert v["arm"]==a and v["seed"]==i
            for k,b in v["code"].items():assert b==u.r.sha(Path(__file__).with_name(k+".py"))
            rep=(report.DATA/d/"repeat.json").is_file()
            r=report.read(d/"repeat.json")if rep else None
            t["fits"].append(dict(seed=i,arm=a,source=v["source"],checked=int(rep),
                        code=u.c.seal(v["code"]),forward=u.r.sha(report.DATA/d/"exam.json"),
                        reverse=u.r.sha(report.DATA/d/"repeat.json")if rep else"pending",
                        seconds=m["seconds"],again=r["seconds"]if rep else -1))
            if not rep:continue
            assert r["proof"]==v
            for z in v["blocks"]:
                t["masks"].extend(z["masks"])
                t["data"].extend(z["data"])
    grade(t)
    for k,rows in t.items():
        for j in range(0,len(rows),1500):
            report.output(f"crossseat_{k}_{1+j//1500:03d}.csv",rows[j:j+1500])
    print("CROSSSEAT",len(t["summary"]),t["verdicts"])
