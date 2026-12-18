"""Isolate full-view timing, graph equivalence and measurement conditions."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from ordered_scores import read


def emit():
    records=[]
    checks=[]
    for timing in sorted(report.DATA.glob("v2wall*/wall_timing.json")):
        folder=timing.parent
        m=read(folder/"settings.json")
        meta=read(folder/"wall_setup.json")
        assert m["setup"]=="wall" and not m["os_input"] and not m["usd"]
        assert meta["input_bytes"]>=1280*720*3*4
        common=dict(run=folder.name,**report.subset(m,"seed checkpoint digest origin ticks load full"),
                    **report.subset(meta,"setup input_bytes state_bytes command_bytes health_bytes"))
        r=read(timing)
        assert len(r["timed"])==2
        file=folder/"wall_comparison.json"
        passed=None
        if file.is_file():
            comparison=read(file)
            if m["checkpoint"].startswith("v2roundtrip"):
                common["transfer"]=report.clock_transfer(folder.name,720,1280)
            passed=True
            for s,a,b in zip(m["cases"],r["timed"],comparison,strict=True):
                q=b["eager"]
                assert q["ticks"]==a["ticks"]==m["ticks"]
                assert b["repeated"]==(a==b["reference"])
                assert q["passed"]==bool(q["events_exact"] and q["max_error"]<=1.e-6)
                passed=passed and b["repeated"] and q["passed"]
                checks.append(dict(**common,case=s,repeated=b["repeated"],
                       **report.subset(q,"max_error events_exact keys buttons moving passed"),
                       **report.subset(a,"tape state applied correct")))
        stats=r["latency"]
        assert stats["all"]["host"]["n"]==2*m["ticks"]
        for what,row in stats.items():
            for scope,s in row.items():
                assert 0<=s["over40"]<=s["missed"]<=s["n"]
                qualified=m["full"] and m["load"]=="isolated" and passed is True
                records.append(dict(**common,part=what,scope=scope,verified=passed,eligible=qualified,
                         p95_goal=s["p95"]<=20.,p99_goal=s["p99"]<=40.,**s))
    for name,data in (("wall_latency",records),("wall_replay",checks)):
        if data:
            report.output(name+".csv",data)


if __name__=="__main__":
    emit()
