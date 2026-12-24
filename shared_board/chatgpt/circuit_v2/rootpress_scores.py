"""ROOTPRESS. No examples, weights, model activity or individual gradients."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from test_rootpress_public import check
import worldschool_train as pause
w=pause.w


def emit():
    t=defaultdict(list)
    for i in (1,2,3):
        d=Path(f"v2rootpress{i}")
        first=d/"exam.json"
        last=d/"repeat.json"
        if not (report.DATA/first).exists():continue
        p=report.read(first)
        one=p["proof"]
        assert one["seed"]==i
        for k,h in one["scripts"].items():assert h==w.digest(Path(__file__).with_name(k+".py"))
        if (report.DATA/last).exists():q=report.read(last)
        else:q=None
        t["fits"].append(dict(seed=i,confirmed=int(q is not None),recipe=one["parent"],program=w.stamp(one["scripts"]),
                   primary=w.digest(report.DATA/first),again=w.digest(report.DATA/last)if q else "pending",
                   seconds=p["seconds"],reverse=q["seconds"]if q else -1,heat=max(p["heat"])))
        if not q:continue
        assert q["proof"]==one
        for k in ("rows","starts","stats"):t[k].extend(one[k])
        t["decisions"].append(one["decision"])
    check(t)
    for key,rows in t.items():
        if rows:report.output(f"rootpress_{key}_001.csv",rows)
    print("ROOTPRESS",len(t["rows"]),t["decisions"])
