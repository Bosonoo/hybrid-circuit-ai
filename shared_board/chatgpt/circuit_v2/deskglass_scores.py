"""DESKGLASS. Release only counts, settings, diagnostic signals and content fingerprints."""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import deskglass_run as run
from deskglass_run import task,digest,signature


def inspect(h,a,i,data,get):
    p=run.folder(h,a,i)
    if not (p/"settings.json").exists():
        return
    meta=get(p/"settings.json")
    assert meta==run.config(h,a,i,get)
    roots=run.opening(h,a,i,get)
    full=(p/"result.json").exists()
    restored=(p/"restart.json").exists()
    assert not restored or full
    seal=digest(p/"settings.json")
    rows,pairs,checked=run.survey(p,seal,roots,get,full)
    mark=dict(actor=a,seed=i,finished_record=int(full),replayed=int(restored))
    data["settings"].append(dict(**mark,settings=seal,trial=meta["protocol"],code=signature(meta["code"]),
        source=meta["reference"],parent=meta["prior"],forecast=meta["forecast"],lens=meta["features"],
        border=meta["border"],gain=meta["gain"],local_weights=meta["weights"],limit=meta["limit"],
        editor=meta["editor"],available=sum(int(bool(v["before"])) for v in roots.values()),
        recorded=len(rows),expected=256,result=digest(p/"result.json") if full else ""))
    data["events"].extend(dict(**mark,**r) for r in rows)
    if not full:
        return
    assert checked==get(p/"result.json")
    if restored:
        assert get(p/"restart.json")==run.stamp(p,checked)
    data["pairs"].extend(dict(**mark,**r) for r in pairs)
    t=checked["totals"]
    for r in t["rows"]:
        data["summary"].append(dict(**mark,**r,writing=t["writing"],initiative=t["initiative"],
            retention=t["retained"],safety=t["safe"],joint=t["joint"],qualified=t["passed"]*int(restored)))


def emit():
    h=report.DATA
    data=defaultdict(list)
    for i in (1,2,3):
        for a in task.old.c.ACTORS:
            inspect(h,a,i,data,lambda p:report.read(p.relative_to(h)))
    for key,rows in data.items():
        for j in range(0,len(rows),440):
            name="deskglass_"+key+"_%02d.csv"%(j//440+1)
            report.output(name,rows[j:j+440])
            assert (report.HERE/"metrics"/name).stat().st_size<940000
    print("DESKGLASS",len(data["events"]),len(data["pairs"]),len(data["settings"]))


if __name__=="__main__":
    emit()
