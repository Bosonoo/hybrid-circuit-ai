"""NIGHTBUS. Publish only branch outcomes using anonymous codes for 23 stations."""
import sys
from pathlib import Path
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import nightbus_run as r
import report
from education_scores import indexed,has


def emit():
    t=defaultdict(list)
    for a in r.c.MODES:
        for i in (1,2,3):
            d=r.place(Path(),i,a)
            if not has(d/"exam.json"):continue
            z,h=indexed(d/"exam.json")
            q=z["proof"]
            assert (a,i)==(q["arm"],q["seed"])
            assert q["base"]==r.g.sha(r.g.site(report.DATA,i,a)/"check.json")
            for k,v in q["code"].items():assert v==r.g.sha(Path(__file__).with_name(k+".py"))
            repeated=has(d/"repeat.json")
            if repeated:
                u,b=indexed(d/"repeat.json")
                assert u["proof"]==q
            t["runs"].append(dict(arm=a,seed=i,exam=h,again=b if repeated else "pending",
                   confirmed=int(repeated),routes=q["routes"],code=r.c.seal(q["code"]),model=q["last"],
                   base=q["base"],seconds=z["seconds"],reverse=u["seconds"]if repeated else -1))
            if not repeated:continue
            for k in r.p.ARMS:
                for row in q["choices"][k]:t["choices"].append(dict(arm=a,seed=i,method=k,**row))
    r.p.check(t)
    for k,items in t.items():
        for j in range(0,len(items),128):
            report.output(f"nightbus_{k}_{j//128+1:03d}.csv",items[j:j+128])
    print("NIGHTBUS",len(t["runs"]),len(t["choices"]),t["decisions"])
