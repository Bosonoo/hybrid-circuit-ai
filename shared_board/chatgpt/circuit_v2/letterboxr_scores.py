"""Public numeric records of held destination choices. No checkpoints, pixels or private content."""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import letterboxr_fit as fit
import letterboxr_run as run
from letterboxr_cases import SEEDS
from letterbox_scores import sha,signature
import report

H=report.DATA


def collect(t,i,k):
    p=fit.folder(H,i,k)
    def take(path):
        return report.read(path.relative_to(H))
    if not (p/"settings.json").is_file():
        return
    cfg=take(p/"settings.json")
    assert cfg==fit.settings(i,k)
    tag=dict(seed=i,arm=k)
    t["settings"].append(dict(**{x:v for x,v in cfg.items() if x!="code"},code=signature(cfg["code"]),
                         source=sha(p/"settings.json")))
    if not (p/"trained.json").is_file():
        return
    training=fit.check(p,cfg,take)
    t["training"].append(dict(**tag,**{x:v for x,v in training.items() if x!="trace"},
                            source=sha(p/"trained.json")))
    t["steps"].extend(dict(**tag,**r) for r in training["trace"])
    if not (p/"result.json").is_file():
        return
    r=take(p/"result.json")
    assert r["seed"]==i and r["arm"]==k and r["trained"]==sha(p/"trained.json")
    assert r["code"]==run.version() and r["decision"]==run.verdict(r["panels"])
    proof="pending"
    if (p/"restart.json").exists():
        assert take(p/"restart.json")==run.receipt(p,r)
        proof=sha(p/"restart.json")
    t["result"].append(dict(**tag,**r["inputs"],**r["decision"],code=signature(r["code"]),
                              source=sha(p/"result.json"),replay=proof))
    for pane in run.PANELS:
        tests=r["panels"][pane]
        for key in run.KINDS:
            output=tests[key]
            items=output["items"]
            assert output["score"]==run.count(pane,items)
            if output["score"]["n"]==output["score"]["seen"] and key=="rendered":
                assert items==tests["direct"]["items"]
            name=dict(**tag,panel=pane,kind=key)
            t["panels"].append(dict(**name,**output["score"],proof=signature(items)))
            t["items"].extend(dict(**name,**x) for x in items)


def emit():
    t=defaultdict(list)
    for i in SEEDS:
        for k in fit.CONDITIONS:
            collect(t,i,k)
    for label,rows in t.items():
        for j in range(0,len(rows),1100):
            report.output("letterboxr_"+label+"_%02d.csv"%(1+j//1100),rows[j:j+1100])
    print("LETTERBOXR",[(r["seed"],r["arm"],r["passed"],r["replay"]!="pending") for r in t["result"]],
          len(t["items"]))


if __name__=="__main__":
    emit()
