"""Verify baselines, publish counters and proof hashes only."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import midstream_run as m
import report


def evidence(h,take):
    out=defaultdict(list)
    for i in (1,2,3):
        for a in m.PARENTS:
            p=m.folder(h,a,i)
            if not (p/"settings.json").exists():
                continue
            cfg=take(p/"settings.json")
            assert cfg==m.settings(h,a,i)
            rec={s:v for s,v in cfg.items() if s not in ("code","randoms")}
            for k in ("code","randoms"):
                rec.update({k+"_"+s:v for s,v in cfg[k].items()})
            out["settings"].append(dict(**rec,proof=m.digest(p/"settings.json")))
            for panel in m.PANELS:
                file=p/(panel+".json")
                if not file.is_file():
                    continue
                _,items,r=m.verified(p,panel,take)
                tag=dict(actor=a,seed=i,panel=panel)
                restart=p/(panel+"_restart.json")
                if restart.is_file():
                    assert take(restart)==m.receipt(file,r)
                out["results"].append(dict(**tag,**r["score"],data=r["proof"],items=r["items"],
                  seconds=r["seconds"],verified=int(restart.is_file()),
                  proof=m.digest(restart) if restart.is_file() else "pending"))
                for x in r["replay"]:
                    out["replay"].append(dict(**tag,draw=x["draw"],snapshot=x["snapshot"],
                       final=x["state"],**x["witness"]))
                out["items"].extend(dict(**tag,**x) for x in items)
    return out


def emit():
    rows=evidence(report.DATA,lambda p:report.read(p.relative_to(report.DATA)))
    for k,v in rows.items():
        report.output("midstream_"+k+".csv",v)
    print("MIDSTREAM",len(rows["settings"]),len(rows["results"]),len(rows["items"]),
          sum(x["verified"] for x in rows["results"]))


if __name__=="__main__":
    emit()
