"""Share timing measurements and traces, with no language coefficients or draft text."""
from pathlib import Path
from collections import defaultdict
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import proofword_verdict as fit
from proofword_fit import ARMS,SPLITS,PARENTS,digest


def evidence(h,take):
    out=defaultdict(list)
    for i in (1,2,3):
        for a in PARENTS:
            p=fit.folder(h,a,i)
            if not (p/"settings.json").exists():
                continue
            cfg=take(p/"settings.json")
            assert cfg==fit.settings(h,a,i,take)
            meta={k:v for k,v in cfg.items() if k!="code"}
            meta.update({"code_"+k:v for k,v in cfg["code"].items()})
            out["settings"].append(dict(**meta,proof=digest(p/"settings.json")))
            if not (p/"trained.json").exists():
                continue
            box=fit.load(p,take)
            who=dict(actor=a,seed=i)
            for k,arm in enumerate(ARMS):
                rec=box["fits"][arm]
                out["fit"].append(dict(**who,arm=arm,added=len(rec["w"]),
                    basis=box["basis"][arm],threshold=rec["threshold"],
                    possible=int(rec["threshold"]<1.),lesson=rec["signals"],tune=rec["validation"],
                    coefficients=rec["proof"],proof=digest(p/"trained.json")))
            if not (p/"results.json").exists():
                continue
            res,items=fit.grade(p,take)
            replay=p/"check.json"
            if replay.exists():
                assert take(replay)==fit.receipt(p)
            out["verdict"].append(dict(**who,**res["verdict"],signals=res["items"],
                review=res["review"],reports=digest(p/"results.json"),repeated=int(replay.exists()),
                proof=digest(replay) if replay.exists() else "pending"))
            for arm in ARMS:
                for s in SPLITS:
                    group=dict(**who,arm=arm,part=s)
                    out["panels"].append(dict(**group,**res["course"][arm][s],signals=res["signals"][arm][s]))
                    out["sites"].extend(dict(**group,**r) for r in items[arm][s])
    return out


def emit():
    data=evidence(report.DATA,lambda p:report.read(p.relative_to(report.DATA)))
    for k,rows in data.items():
        if k!="sites":
            report.output("proofword_"+k+".csv",rows)
        else:
            for i in (1,2,3):
                subset=[v for v in rows if v["seed"]==i]
                if subset:
                    report.output("proofword_sites_0"+str(i)+".csv",subset)
    print("PROOFWORD",len(data["settings"]),len(data["verdict"]),len(data["panels"]),len(data["sites"]))


if __name__=="__main__":
    emit()
