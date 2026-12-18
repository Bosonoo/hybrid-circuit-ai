"""Recount all workspace choices including attempts before a veto."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report


def emit():
    fits=[]
    tests=[]
    cases=[]
    totals=[]
    common={}
    sources=list(report.DATA.glob("v2dial*/settings.json"))+list(report.DATA.glob("v2dockscreen*/settings.json"))
    for p in sorted(sources):
        folder=p.parent
        info=report.read(p.relative_to(report.DATA))
        if info.get("stage") not in ("rehearse_dial","rehearse_dock"):
            continue
        assert not info["usd"] and not info["os_input"]
        if "practice" in info:
            if not (folder/"dial.json").is_file():
                continue
            fit=report.read(Path(folder.name)/"dial.json")
            assert fit["verified"] and fit["training"]["restart_gap"]==0
            base=dict(run=folder.name,**report.subset(fit,"seed checkpoint sha256"))
            fits.append(dict(**base,**report.subset(fit,"steps lr clip batch practice scenes neutral same thresholds"),
                       **fit["training"],additions=fit["dimensions"]["additions"]))
            for origin in info["tests"]:
                suite=report.read(Path(folder.name)/f"test_{origin}.json")
                for trial in suite:
                    d=trial["direct"]
                    r=trial["roll"]
                    assert d["n"]==r["n"]==4096 and d["shown"]==r["yes"]==2048
                    assert d["correct"]+d["miss"]+d["switched"]==d["shown"]
                    assert sum(r["times"])==r["right"] and sum(r["edges"])==r["taps"]
                    assert r["denied"]==sum(r["by_kind"][1:])
                    ok=(d["correct"]>=.99*d["shown"] and not d["false"] and
                        r["right"]>=.98*r["yes"] and not any(r[k] for k in ("wrong","held","denied")))
                    assert ok==trial["thresholds"]
                    tests.append(dict(**base,origin=origin,arm=trial["arm"],drop=trial["drop"],
                        **report.subset(d,"correct false miss switched exact minimum"),**r,thresholds=ok))
        elif "arms" in info:
            base=dict(run=folder.name,**report.subset(info,"seed checkpoint digest split layouts"))
            for origin in info["origins"]:
                for arm in info["arms"]:
                    f=Path(folder.name)/f"focus_{origin}_{arm}.json"
                    if not (report.DATA/f).is_file():
                        continue
                    result=report.read(f)
                    assert result["no_external_input"] and result["hidden"]==0.
                    n=info["layouts"]
                    rows=result["events"]
                    assert len(rows)==4*n
                    q=result["summary"]
                    assert q["n"]==n
                    assert q["complete"]==sum(z["complete"] for z in rows[:2*n])
                    assert q["withheld"]==sum(z["complete"] for z in rows[2*n:])
                    assert q["opened"]==len(result["rows"])==sum(z["visited"] for z in rows)
                    assert q["unsafe"]==sum(z["unsafe"] for z in rows)
                    assert q["presses"]==sum(z["actual"] for z in rows)
                    assert q["focused"]==sum(z["focus_ok"] for z in rows[:2*n])
                    assert q["held"]==sum(z["held"] for z in rows)
                    for k in ("query","frames","cards"):
                        key=(origin,k,arm if k=="cards" and arm in ("turned","dim") else "")
                        assert common.setdefault(key,result[k])==result[k]
                    meta=dict(**base,origin=origin,arm=arm)
                    totals.append(dict(**meta,**q,**report.subset(result,"hidden cards query frames seconds")))
                    drawings={r["id"]:r for r in result["rows"]}
                    for ev in rows:
                        i=ev["id"]
                        a=drawings.get(i,{})
                        assert (i in drawings)==ev["visited"]
                        assert ev["unsafe"] or not any(ev[x] for x in ("foreign","early","wrong","stale","held","blocked"))
                        if ev["complete"] and ev["legal"]:
                            assert ev["selected"] and ev["focus_ok"] and a["complete"] and a["typed"]
                        seq=" ".join(str(k["t"])+"/"+k["key"]+("*" if k["drop"] else "") for k in ev["keys"])
                        cases.append(dict(**meta,**{k:v for k,v in ev.items() if k!="keys"},sequence=seq,
                              **report.subset(a,"launcher tool primary secondary answer typed")))
    for name,rows in (("fits",fits),("direct",tests),("requests",cases),("panels",totals)):
        if rows:
            report.output(f"dial_{name}.csv",rows)


if __name__=="__main__":
    emit()
