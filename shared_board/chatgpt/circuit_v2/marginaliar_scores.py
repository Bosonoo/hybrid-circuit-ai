"""MARGINALIAR. Regrade every old and new observation before publication."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import marginaliar_release as lab

def evidence(t,h,a,i,get):
    p=lab.folder(h,a,i)
    if not (p/"settings.json").exists():
        return
    cfg=get(p/"settings.json")
    assert cfg==lab.settings(h,a,i)
    key=dict(actor=a,seed=i)
    t["setup"].append(dict(**{s:value for s,value in cfg.items() if s!="code"},
              **{"code_"+k:v for k,v in cfg["code"].items()},proof=lab.digest(p/"settings.json")))
    weights=get(lab.base.folder(h,a,i)/"fit.json")["weights"]
    for v in lab.FRESH:
        f=p/(v+".json")
        if not f.is_file():
            return
        r=get(f)
        assert r["panel"]==v and lab.digest(f.with_suffix(".private"))==r["words"]
        lab.load(h,a,i,v,cfg,weights,get)
        t["inputs"].append(dict(**key,probe=v,details=r["records"],private_proof=r["words"],
                                timing=r["seconds"],receipt=lab.digest(f),**r["sizes"]))
    if not (p/"result.json").exists():
        return
    done,marks,records=lab.verified(h,a,i,cfg,weights,get)
    assert done==get(p/"result.json")
    again=int((p/"restart.json").is_file())
    if again:
        assert get(p/"restart.json")==lab.replay(p)
    t["answer"].extend(dict(**key,**r) for r in marks)
    t["records"].extend(dict(**key,**r) for r in records)
    t["totals"].extend(dict(**key,**r) for r in done["totals"])
    t["summary"].extend(dict(**key,**r) for r in done["summary"])
    t["decision"].append(dict(**key,replayed=again,**done["decision"],source=lab.digest(p/"result.json"),
           **{"prior_test_"+k:v for k,v in done["original"].items()}))


def emit():
    t=defaultdict(list)
    for i in (1,2,3):
        for a in lab.PARENTS:
            evidence(t,report.DATA,a,i,lambda p:report.read(p.relative_to(report.DATA)))
    for k,q in t.items():
        n=300 if k=="records" else 850
        for x in range(0,len(q),n):
            report.output("marginaliar_"+k+"_%02d.csv"%(1+x//n),q[x:x+n])
    print("MARGINALIAR",len(t["inputs"]),len(t["answer"]),len(t["decision"]))


if __name__=="__main__":
    emit()
