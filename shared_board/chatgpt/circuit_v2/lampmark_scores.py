"""Recheck examiner controls for supplied passages, without releasing strings."""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import lampmark as l


def evidence(h,take):
    data=defaultdict(list)
    for i in (1,2,3):
        for a in l.PARENTS:
            p=l.folder(h,a,i)
            if not (p/"settings.json").exists():
                continue
            who=dict(actor=a,seed=i)
            meta=take(p/"settings.json")
            assert meta==l.settings(h,a,i)
            info={k:v for k,v in meta.items() if k!="code"}
            info.update({"code_"+k:v for k,v in meta["code"].items()})
            data["settings"].append(dict(**info,proof=l.digest(p/"settings.json")))
            if not (p/"result.json").exists():
                continue
            result,items,private=l.evidence(p,take)
            check=p/"restart.json"
            if check.is_file():
                assert take(check)==l.receipt(p,private)
            data["scores"].append(dict(**who,**result["totals"],data=result["record"],ranks=result["rank"],
                seconds=result["seconds"],verified=int(check.is_file()),
                replay=l.digest(check) if check.is_file() else "pending"))
            data["samples"].extend(dict(**who,**x) for x in items)
            for k in ("ranks","details"):
                data[k].extend(dict(**who,**x) for x in private[k])
    return data


def emit():
    d=evidence(report.DATA,lambda p:report.read(p.relative_to(report.DATA)))
    for k,v in d.items():
        for j in range(0,len(v),1200):
            report.output("lampmark_"+k+"_%02d.csv"%(1+j//1200),v[j:j+1200])
    print("LAMPMARK",len(d["settings"]),len(d["scores"]),len(d["samples"]),len(d["details"]))


if __name__=="__main__":
    emit()
