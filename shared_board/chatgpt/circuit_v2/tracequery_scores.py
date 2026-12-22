"""TRACEQUERY. Per-reading ballots and distances only. No fitted states or message text."""
from pathlib import Path
import sys
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import tracequery_run as t
from tracequery_run import digest,signature


def emit():
    h=report.DATA
    rows=defaultdict(list)
    for i in (1,2,3):
        for a in t.main.probe.c.ACTORS:
            for k in (("local","gru") if a=="barebriefbase" else ("local",)):
                p=t.folder(h,a,i,k)
                if not (p/"settings.json").is_file():
                    continue
                def read(name):
                    return report.read((p/(name+".json")).relative_to(h))
                cfg=read("settings")
                assert cfg==t.config(h,a,i,k)
                done=(p/"restart.json").exists()
                ready=(p/"result.json").exists()
                tag=dict(actor=a,seed=i,kind=k)
                proof=digest(p/"result.json") if ready else ""
                rows["fits"].append(dict(**tag,parent=cfg["parent"],code=signature(cfg["files"]),
                    setup=digest(p/"settings.json"),result=proof,ready=int(ready),replayed=int(done)))
                if not ready:
                    assert not done
                    continue
                obj=read("result")
                assert digest(p/"settings.json")==obj["config"]
                if done:
                    assert read("restart")==dict(result=proof,replayed=1)
                prior=t.main.folder(h,a,i,k)
                data=report.read((prior/"result.json").relative_to(h))
                groups=t.summarize(obj["tables"],data["tables"]["new"])
                assert groups==obj["groups"]
                assert len(obj["observations"])==96 and len(groups)==24
                for record in groups:
                    rows["summary"].append(dict(**tag,**record))
                for record in obj["observations"]:
                    rows["centres"].append(dict(**tag,**record))
                for arm,by in obj["tables"].items():
                    for method,columns in by.items():
                        for j in range(128):
                            bits={name:sum(x<<v for v,x in enumerate(col[j])) for name,col in columns.items()}
                            rows["answers"].append(dict(**tag,arm=arm,method=method,pair=j//2,side_id=j%2,**bits))
    for key,table in rows.items():
        for j in range(0,len(table),4500):
            name="tracequery_"+key+"_%02d.csv"%(1+j//4500)
            report.output(name,table[j:j+4500])
            assert (report.HERE/"metrics"/name).stat().st_size<940000
    print("TRACEQUERY",len(rows["fits"]),len(rows["summary"]),len(rows["answers"]))


if __name__=="__main__":
    emit()
