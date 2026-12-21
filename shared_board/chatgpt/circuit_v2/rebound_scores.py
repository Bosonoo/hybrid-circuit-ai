"""REBOUND. Verify the unchanged choices, matched exposures, replies and reloads."""
import sys
from pathlib import Path
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from rebound_run import (old,MODELS,digest,sig,decks,COUNT,settings,folder,restore,config,
                          lesson,confirm,summaries,measure,VERSIONS,REPLAY,DEMO,VIEWS)
from rebound_cases import LESSONS,UPDATES,PHOTOS,BATCH,chosen
from rebound_cell import SIZE


ROOT=report.DATA


def get(path):
    return report.read(path.relative_to(ROOT))


def training(t,a,i,data):
    p=lesson(ROOT,a,i)
    if not (p/"settings.json").exists():
        return
    cfg=get(p/"settings.json")
    assert cfg==config(ROOT,a,i,data)
    key=dict(arm=a,seed=i)
    t["settings"].append(dict(**{k:v for k,v in cfg.items() if k not in ("code","versions")},
          **{"code_"+k:v for k,v in cfg["code"].items()},**{"data_"+k:v for k,v in data[-1].items()}))
    observed=[]
    for j,r in enumerate(data[0]):
        path=p/("course%02d.json"%j)
        if not path.exists():
            return
        x=get(path)
        assert x["case"]==sig(r) and x["setup"]==sig(cfg) and x["j"]==j
        assert x["file"]==digest(path.with_suffix(".pt"))
        assert x["policy"]==chosen(j) and len(x["receipts"])==6
        observed.append(digest(path))
        t["practice"].append(dict(**key,j=j,history=x["opening"],setup=x["setup"],
                                 proof=observed[-1],file=x["file"],seconds=x["seconds"]))
        for v in x["receipts"]:
            t["demo"].append(dict(**key,j=j,hold_actor=chosen(j),**v))
    if not (p/"lessons.json").is_file():
        return
    assert get(p/"lessons.json")==dict(setup=sig(cfg),digests=observed)
    fits={}
    for k in VERSIONS:
        path=p/(k+".json")
        if not path.exists():
            continue
        model=restore(ROOT,a,i,k,cfg)
        x=get(path)
        assert x["early"]==digest(p/(k+"0100.pt")) and x["replay"]["n"]==BATCH*SIZE*10
        assert len(x["steps"])==UPDATES and x["steps"][-1]["weights"]==x["trained"]
        fits[k]=digest(path)
        t["fits"].append(dict(**key,version=k,source=x["lesson"],initial=x["start"],early=x["early"],
             actual=x["trained"],final=x["final"],replay=x["replay"]["model_optimizer_state"],
             delta=x["replay"]["decisions"],loss=sig(x["replay"]["losses"]),
             gradient=x["replay"]["derivative"],seconds=x["seconds"],receipt=fits[k]))
        for j,row in enumerate(x["steps"],1):
            assert row["j"]==j
            t["steps"].append(dict(**key,version=k,**row))
    if not (p/"result.json").exists():
        return
    assert len(fits)==len(VERSIONS)
    assert get(p/"result.json")==dict(settings=sig(cfg),lesson=digest(p/"lessons.json"),completed=fits)
    again=int((p/"restart.json").exists())
    if again:
        assert get(p/"restart.json")==dict(receipt=digest(p/"result.json"),repeated=list(DEMO))
    t["study"].append(dict(**key,restart=again,source=digest(p/"result.json"),policies=len(fits),
                  openings=LESSONS,samples=PHOTOS,exposures=BATCH*UPDATES))


def evidence(t,a,i,data):
    p=folder(ROOT,a,i)
    if not (p/"settings.json").exists():
        return
    cfg=get(p/"settings.json")
    assert cfg==settings(ROOT,a,i,data)
    key=dict(arm=a,seed=i)
    t["source"].append(dict(**key,setup=sig(cfg),before=cfg["earlier"],study=cfg["weights"],
                          **{"code_"+k:v for k,v in cfg["code"].items()}))
    parent=old.folder(ROOT,a,i)
    hashes=get(parent/"result.json")["proof"]
    receipts=[]
    measurements=[]
    for j,(r,phrases) in enumerate(zip(data[1],data[2],strict=True)):
        path=p/("case%02d.json"%j)
        if not path.exists():
            break
        x=get(path)
        assert x["case"]==sig(r) and x["config"]==sig(cfg) and x["j"]==j
        assert x["tape"]==digest(path.with_suffix(".private"))
        confirm(x["record"],get(path.with_suffix(".private")))
        if j<COUNT:
            assert x["source"]==hashes[j]==digest(parent/path.name)
            prev=get(parent/path.name)["record"]
            assert x["record"]["start"]==prev["opened"]
            for e in old.EVENTS:
                stem=x["record"]["trials"][e]
                ref=prev["events"][e]["plans"]["learned"]
                assert stem["forecast"]==ref["reply"]
                if stem["pages"]:
                    for view in VIEWS:
                        assert stem["pages"][view]["baseline"]==ref["views"][view]
        else:
            assert not x["source"]
        receipts.append(digest(path))
        details=measure(x["record"],j,r,phrases)
        measurements.extend(details)
        t["choices"].extend(dict(**key,**u) for u in details)
        t["files"].append(dict(**key,j=j,record=receipts[-1],source=x["source"],setup=x["config"],
                  tape=x["tape"],seconds=x["seconds"],opening=x["record"]["start"]["live"]))
    if not (p/"result.json").exists():
        return
    result=summaries(measurements)
    assert get(p/"result.json")==dict(setup=sig(cfg),proofs=receipts,rows=sig(measurements),report=result)
    again=int((p/"restart.json").exists())
    if again:
        assert get(p/"restart.json")==dict(proof=digest(p/"result.json"),verified=list(REPLAY))
    for k,rows in result.items():
        t[k].extend(dict(**key,replayed=again,**row) for row in rows)
    t["complete"].append(dict(**key,restart=again,receipt=digest(p/"result.json"),
                         assignments=len(receipts),rows=len(measurements)))


def emit():
    if not any(ROOT.glob("v2reboundfit*/settings.json")):
        return
    data=decks(ROOT)
    t=defaultdict(list)
    for i in (1,2,3):
        for a in MODELS:
            training(t,a,i,data)
            evidence(t,a,i,data)
    print("REBOUND",len(t["practice"]),len(t["fits"]),len(t["files"]),len(t["complete"]))
    for k,rows in t.items():
        for j in range(0,len(rows),1400):
            report.output("rebound_"+k+"_%02d.csv"%(1+j//1400),rows[j:j+1400])


if __name__=="__main__":
    emit()
