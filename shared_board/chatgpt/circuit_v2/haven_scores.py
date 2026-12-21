"""HAVEN. Verify fit, optical choices, preserved state and replay. No names or text."""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from haven_run import (fits,folder,setup,material,MODELS,config,read,sig,digest,
                       ACTIONS,EVENTS,RESTART,judge,summarize,cross,match)
from haven_fit import VERSIONS,restore,screen,encode,measure

ROOT=report.DATA


def get(p):
    return report.read(p.relative_to(ROOT))


def training(t,i,deck,encoded):
    p=fits(ROOT,i)
    if not (p/"settings.json").is_file():
        return
    cfg=get(p/"settings.json")
    assert cfg==config(i,deck[-1])
    t["settings"].append(dict(**{k:v for k,v in cfg.items() if k!="code"},
         **{"code_"+k:v for k,v in cfg["code"].items()},**{"design_"+k:v for k,v in deck[-1].items()}))
    keys,index,table=encoded
    data={}
    links={}
    for k in VERSIONS:
        path=p/(k+".json")
        if not path.exists():
            continue
        m=restore(ROOT,i,k,cfg)
        ck=get(path)
        assert ck["proof"]["n"]==320 and digest(p/(k+"0100.pt"))==ck["early"]
        assert ck["steps"][-1]["weights"]==ck["weights"] and ck["steps"][-1]["step"]==256
        for r in ck["steps"]:
            assert 0<=r["right"]<=32
            t["steps"].append(dict(policy=k,seed=i,**r))
        t["fits"].append(dict(seed=i,policy=k,config=ck["setup"],receipt=digest(path),
            first=ck["early"],final=ck["checkpoint"],weights=ck["weights"],replay=ck["replay"],
            seconds=ck["seconds"],**{"test_"+u:v for u,v in ck["proof"].items()}))
        data[k]=screen(m,keys,table,deck[1])
        links[k]=digest(path)
    if not (p/"result.json").exists():
        return
    verdict=measure(data)
    assert get(p/"result.json")==dict(config=digest(p/"settings.json"),links=links,results=data,verdict=verdict)
    replay=int((p/"restart.json").is_file())
    if replay:
        assert get(p/"restart.json")==dict(result=digest(p/"result.json"),probes=sig(data))
    for k,info in data.items():
        for name,rows in info.items():
            t[name].extend(dict(seed=i,policy=k,**r) for r in rows)
    t["screen"].extend(dict(seed=i,restarted=replay,**r) for r in verdict)


def evidence(t,i,a,deck):
    p=folder(ROOT,a,i)
    if not (p/"settings.json").exists():
        return
    cfg=get(p/"settings.json")
    assert cfg==setup(ROOT,a,i,deck)
    key=dict(seed=i,arm=a)
    t["source"].append(dict(**key,receipt=digest(p/"settings.json"),setup=sig(cfg),parent=cfg["earlier"],
                             study=cfg["study"],cross=cfg["cross"],**{"code_"+k:v for k,v in cfg["code"].items()}))
    old=cross.prev.folder(ROOT,a,i)/"new"
    prev=cross.folder(ROOT,a,i)
    receipts=[]
    records=[]
    for j,r in enumerate(deck[2]):
        path=p/("case%02d.json"%j)
        if not path.exists():
            break
        x=get(path)
        source=get(old/path.name)
        assert x["setup"]==sig(cfg) and x["index"]==j and digest(old/path.name)==x["source"]
        assert source["record"]["opened"]==x["record"]["opened"]
        assert source["case"]==sig(r)
        z=x["record"]
        before=get(prev/path.name)["record"] if j<cross.COUNT else None
        for ev in cross.EVENTS:
            branch=z["events"][ev]
            first=branch["plans"]["ordinary"]
            assert first["state"]==source["record"]["events"][ev]["prior"]
            if before:
                for v in branch["plans"].values():
                    ex=before["events"][ev]["rows"][v["mask"]]
                    assert v["state"]==ex["stimulus"]
                    match(ex,v["reply"])
        receipts.append(digest(path))
        t["files"].append(dict(**key,j=j,setup=x["setup"],source=x["source"],record=receipts[-1],
          seconds=x["seconds"],question=z["question"],opened=z["opened"]["live"]))
        records.extend(judge(z,j,r,deck[3][j]))
    t["cases"].extend(dict(**key,**r) for r in records)
    if not (p/"result.json").exists():
        return
    summary=summarize(records)
    assert get(p/"result.json")==dict(config=sig(cfg),proof=receipts,judged=sig(records),summary=summary)
    restart=int((p/"restart.json").exists())
    if restart:
        assert get(p/"restart.json")==dict(receipt=digest(p/"result.json"),replayed=list(RESTART))
    for name,rows in summary.items():
        t[name].extend(dict(**key,**r) for r in rows)
    t["decision"].append(dict(**key,finished=digest(p/"result.json"),replay=restart,
                            histories=len(receipts),interventions=len(records)))


def emit():
    if not any(ROOT.glob("v2havenfit*/settings.json")):
        return
    deck=material(ROOT)
    encoded=encode(ROOT,*deck[:2])
    t=defaultdict(list)
    for i in (1,2,3):
        training(t,i,deck,encoded)
        for a in MODELS:
            evidence(t,i,a,deck)
    print("HAVEN",len(t["fits"]),len(t["screen"]),len(t["cases"]),len(t["decision"]))
    for k,rows in t.items():
        for j in range(0,len(rows),1150):
            report.output("haven_"+k+"_%02d.csv"%(1+j//1150),rows[j:j+1150])


if __name__=="__main__":
    emit()
