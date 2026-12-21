"""Check the actor's private replies and evidence, release only scores and hashes."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from selfname_finish import (base,folder,method,digest,BODIES,PANELS)
from selfname_run import (signature,DRAWS,SOURCES,EVENTS,analyse,read)

HOME=report.DATA


def get(path):
    return report.read(path.relative_to(HOME))


def collect(t,h,a,i):
    p=folder(h,a,i)
    key=dict(arm=a,seed=i)
    old=p.parent/"settings.json"
    if old.is_file():
        assert get(old)==base.method(h,a,i)
        t["early"].append(dict(**key,receipt=digest(old),records=0,stage="batch_interface"))
    if not (p/"settings.json").exists():
        return
    cfg=method(h,a,i)
    assert cfg==get(p/"settings.json")
    t["settings"].append(dict(**key,**{k:v for k,v in cfg.items() if k not in ("arm","seed","code")},
          **{"code_"+k:v for k,v in cfg["code"].items()},proof=digest(p/"settings.json")))
    checks={}
    gates=[]
    for panel in PANELS:
        z=dict(**key,panel=panel)
        path=p/(panel+".json")
        if not path.exists():
            return
        doc=get(path)
        assert doc["setup"]==signature(cfg) and doc["panel"]==panel
        assert doc["text"]==digest(path.with_suffix(".private"))
        trial,out=analyse(doc,read(path.with_suffix(".private")))
        assert signature(trial)==doc["records"] and out==doc["out"]
        checks[panel]=digest(path)
        gates.append(out["verdict"]["overall"])
        t["panels"].append(dict(**z,proof=checks[panel],parent=doc["setup"],model=doc["model"]["model"],
              page=doc["model"]["page"],body=doc["model"]["body"],gate=doc["model"]["decision"],
              answers=doc["text"],records=doc["records"],seconds=doc["seconds"]))
        for draw in DRAWS:
            origin=doc["starts"][str(draw)]
            meta=dict(**z,draw=draw)
            t["states"].append(dict(**meta,book=origin["book"],**origin["tensors"]))
            for row in origin["light"]:
                t["pages"].append(dict(**meta,**row))
            for e in EVENTS:
                rec=doc["wires"][str(draw)][e]
                for k in SOURCES:
                    m=rec["details"][k]
                    t["requests"].append(dict(**meta,event=e,source=k,**m))
        for row in doc["blank"]:
            t["pages"].append(dict(**z,draw=-1,**row))
        for table,data in {**trial,**out}.items():
            t[table].extend(dict(**z,**r) for r in ([data] if type(data)==dict else data))
    result=p/"result.json"
    if not result.is_file():
        return
    assert get(result)==dict(settings=digest(p/"settings.json"),reports=checks)
    restored=int((p/"restart.json").exists())
    if restored:
        assert get(p/"restart.json")==dict(receipt=digest(result),replayed=cfg["repeat"])
    t["finished"].append(dict(**key,restored=restored,exam=digest(result),
                      joint=int(all(gates) and restored)))


def emit():
    t=defaultdict(list)
    for i in (1,2,3):
        for a in BODIES:
            collect(t,HOME,a,i)
    print("SELFNAME",len(t["early"]),len(t["trials"]),len(t["finished"]))
    for name,rows in t.items():
        for j in range(0,len(rows),760):
            report.output("selfname_"+name+"_%02d.csv"%(1+j//760),rows[j:j+760])


if __name__=="__main__":
    emit()
