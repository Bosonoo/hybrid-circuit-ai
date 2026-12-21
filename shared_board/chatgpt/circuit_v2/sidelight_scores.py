"""Publish counters for SIDELIGHT fit and free answers separately."""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import sidelight_run as probe
from sidelight_run import PARENTS,lesson,PANELS,digest


def evidence(h,take):
    data=defaultdict(list)
    for i in (1,2,3):
        for a in PARENTS:
            who=dict(actor=a,seed=i)
            p=lesson.folder(h,a,i)
            if not (p/"settings.json").exists():
                continue
            s=take(p/"settings.json")
            assert s==lesson.settings(h,a,i)
            fields={k:v for k,v in s.items() if k not in ("code","features")}
            fields.update({"code_"+k:v for k,v in s["code"].items()})
            data["settings"].append(dict(**fields,features="|".join(s["features"]),settings=digest(p/"settings.json")))
            if not (p/"fit.json").is_file():
                continue
            train=lesson.inspect(p,take)
            weights=dict(zip([*s["features"],"bias"],train["w"],strict=True))
            data["voltages"].append(dict(**who,**weights,threshold=train["threshold"],fit=digest(p/"fit.json"),
                    pins=train["pins"],proof=train["weights"],signals=train["signals"],validation=train["validation"]))
            for stage in ("lesson","tune"):
                data["course"].append(dict(**who,stage=stage,**train[stage],proof=train["weights"],check="fit"))
            if not (p/"blind.json").is_file():
                continue
            test=lesson.evidence(p,take)
            receipt=p/"check.json"
            if receipt.is_file():
                assert take(receipt)==lesson.report(train,test)
            data["course"].append(dict(**who,stage="blind",**test["result"],proof=test["record"],
                 check=digest(receipt) if receipt.is_file() else "pending"))
            loc=probe.folder(h,a,i)
            if not (loc/"settings.json").exists():
                continue
            meta=take(loc/"settings.json")
            assert meta==probe.design(h,a,i)
            pref={k:v for k,v in meta.items() if k!="code"}
            pref.update({"code_"+k:v for k,v in meta["code"].items()})
            data["design"].append(dict(**pref,source=digest(loc/"settings.json")))
            for panel in PANELS:
                if not (loc/(panel+".json")).exists():
                    continue
                tag=dict(**who,panel=panel)
                trials,items,proof=probe.verified(h,a,i,panel,take)
                restart=loc/(panel+"_restart.json")
                if restart.exists():
                    assert take(restart)==probe.receipt(loc,panel,trials)
                data["results"].append(dict(**tag,**proof["score"],prior=proof["prior"],work=proof["work"],
                    items=proof["items"],seconds=proof["seconds"],verified=int(restart.is_file()),
                    repeat=digest(restart) if restart.is_file() else "pending"))
                data["items"].extend(dict(**tag,**x) for x in items)
                for d,x in enumerate(trials["active"]):
                    data["replay"].append(dict(**tag,draw=d,**x["run"],file=x["proof"],before=x["state"]))
    return data


def emit():
    d=evidence(report.DATA,lambda p:report.read(p.relative_to(report.DATA)))
    for k,v in d.items():
        report.output("sidelight_"+k+".csv",v)
    print("SIDELIGHT",len(d["settings"]),len(d["course"]),len(d["results"]),len(d["items"]))


if __name__=="__main__":
    emit()
