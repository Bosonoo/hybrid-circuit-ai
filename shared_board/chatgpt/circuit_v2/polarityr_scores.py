"""POLARITYR. Recheck training, per-case outputs and two distinct authority controls."""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from polarityr_fit import (ancestor,base,decision,design,config,encode,folder,restore,signature,checksum,screen,summary,
                          VERSIONS,digest,STEPS,COUNT,BATCH)

ROOT=report.DATA


def get(path):
    return report.read(path.relative_to(ROOT))


def evidence(t,i,items,data):
    p=folder(ROOT,i)
    if not (p/"settings.json").exists():
        return
    cfg=get(p/"settings.json")
    assert cfg==config(ROOT,i,items[-1])
    header={k:v for k,v in cfg.items() if k not in ("rates","code")}
    courses=items[-1]
    t["settings"].append(dict(**header,**{"time"+str(j):v for j,v in enumerate(cfg["rates"])},
          **{"code_"+k:v for k,v in cfg["code"].items()},
          **{"data_"+k:signature(v) for k,v in courses.items()}))
    results={}
    links={}
    for k in VERSIONS:
        path=p/(k+".json")
        if not path.exists():
            continue
        tag=dict(version=k,seed=i)
        f=restore(ROOT,i,k,cfg)
        fit=get(path)
        assert fit["proof"]["n"]==10*BATCH
        assert fit["early"]==digest(p/(k+"0100.pt")) and checksum(f)==fit["weights"]
        assert fit["steps"][-1]["step"]==STEPS and fit["steps"][-1]["weights"]==fit["weights"]
        for row in fit["steps"]:
            assert 0<=row["right"]<=row["visible"]<=BATCH
            t["steps"].append(dict(**tag,**row))
        links[k]=digest(path)
        t["fits"].append(dict(**tag,settings=fit["setup"],receipt=links[k],resume=fit["early"],
             end=fit["checkpoint"],weights=fit["weights"],seconds=fit["seconds"],replay=fit["replay"],
             updates=STEPS,examples=STEPS*BATCH,unique_slots=COUNT,active_per_pass=COUNT-384,
             gradients=fit["proof"]["gradients"],decisions=fit["proof"]["decisions"],
             combined=fit["proof"]["model_optimizer_state"]))
        results[k]=screen(f,items,data)
    if not (p/"result.json").exists():
        return
    before=get(p/"prior.json")
    old=get(base.folder(ROOT,i)/"result.json")["results"]
    assert ancestor(ROOT,i,items,data,old)==before
    changes,verdict=decision(before,results)
    t["changes"].extend(dict(seed=i,**r) for r in changes)
    for k,v in before.items():
        t["prior"].extend(dict(seed=i,version=k,**r) for r in v["pairs"] if r["panel"].startswith("extra_"))
    assert get(p/"result.json")==dict(setup=digest(p/"settings.json"),results=results,
                links=links,verdict=verdict,parent=digest(p/"prior.json"),changes=changes)
    flag=int((p/"restart.json").exists())
    if flag:
        assert get(p/"restart.json")==dict(result=digest(p/"result.json"),versions=list(VERSIONS))
    for k,block in results.items():
        for part,rows in block.items():
            t[part].extend(dict(version=k,seed=i,**r) for r in rows)
    t["decision"].extend(dict(seed=i,replayed=flag,receipt=digest(p/"result.json"),**r) for r in verdict)


def emit():
    if not any(ROOT.glob("v2polarityrfit*/settings.json")):
        return
    items=design(ROOT)
    data=encode(ROOT,items)
    tables=defaultdict(list)
    for i in (1,2,3):
        evidence(tables,i,items,data)
    print("POLARITYR",len(tables["fits"]),len(tables["pairs"]),len(tables["decision"]))
    for k,rows in tables.items():
        for j in range(0,len(rows),1700):
            report.output("polarityr_"+k+"_%02d.csv"%(1+j//1700),rows[j:j+1700])


if __name__=="__main__":
    emit()
