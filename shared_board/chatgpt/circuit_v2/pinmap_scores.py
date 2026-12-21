"""PINMAP. Save measurements without the reader weights, documents or visual input."""
from pathlib import Path
import sys
import math
from collections import defaultdict

sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from pinmap_run import (folder,old,digest,settings,checked,check_load,signature,restore,
                         results,contrasts,frozen,BODIES,KINDS,PANELS)
from pinmap_change import LIMIT
from insetr_screen import stats
from inset_cases import STEPS,BATCH

ROOT=report.DATA


def get(p):
    return report.read(p.relative_to(ROOT))


def verify(t,a,i,panels,locked,common):
    p=folder(ROOT,a,i)
    if not (p/"settings.json").is_file():
        return
    cfg=get(p/"settings.json")
    prev=old.folder(ROOT,a,i)
    original=get(prev/"settings.json")
    source=dict(sha256=original["parent"],count=original["total"]-original["weights"])
    assert cfg==settings(ROOT,a,i,source,locked)
    t["settings"].append(dict(**{k:v for k,v in cfg.items() if k!="code"},**cfg["code"]))
    brief={}
    checks={}
    for label in KINDS:
        tag=dict(arm=a,seed=i,policy=label)
        f=prev/"mixed" if label=="native" else p/label
        if not (f/"settings.json").is_file():
            continue
        setup=get(f/"settings.json")
        assert setup==checked(prev,label,cfg)
        if not (f/"real.json").exists():
            continue
        entry=get(f/"real.json")
        assert entry["proof"]["n"]==10*BATCH and entry["proof"]["target_step"]==110
        assert entry["replay"] and entry["settings"]==signature(setup)
        assert all(math.isfinite(x) for x in entry["proof"]["losses"])
        check_load(f/"real0100.pt",entry["early"],setup,"real",100)
        restore(f,setup,"real")
        steps=entry["stats"]
        assert [u["step"] for u in steps]==sorted([1,2,10,100,110,*range(64,STEPS+1,64)])
        for row in steps:
            assert all(math.isfinite(x) for k,x in row.items() if k!="weights")
            t["steps"].append(dict(**tag,**row))
        t["fits"].append(dict(**tag,practice=setup["course"],settings=signature(setup),
             initial=setup["initial"],end=entry["weights"],replayed=10,steps=STEPS,
             seconds=entry["seconds"],first=entry["early"],file=entry["checkpoint"],
             receipt=digest(f/"real.json"),proof=signature(entry["proof"])))
        path=p/(label+".json")
        if not path.exists():
            continue
        m=get(path)
        assert entry["weights"]==m["learned"] and digest(f/"real.json")==m["proof"]
        board=m["measures"]
        if label=="native":
            reference=get(prev/"mixed.json")["data"]
            assert board["prior"]["assigned"]==reference["later"]
            assert board["prior"]["cross"]==reference["crossed"]
            assert 0.<=m["restored"]<=LIMIT
            extra=get(prev/"exchanged.json")["data"]
            assert len(extra["later"]["pairs"])==64
            t["shuffled"].append(dict(arm=a,seed=i,**stats(extra["later"])))
        else:
            assert m["restored"] is None
        if label=="common":
            key=m["mapping"],m["learned"],signature(board),signature(steps),signature(entry["proof"])
            assert key==common.setdefault(i,key)
            t["common"].append(dict(**tag,mapping=key[0],output=key[2],updates=key[3],replay=key[4]))
        brief[label]=list(contrasts(board,panels))
        assert brief[label]==m["summary"]
        checks[label]=digest(path)
        t["maps"].append(dict(**tag,code=m["mapping"],parity=m["restored"],record=checks[label]))
        for area in PANELS:
            sheet=board[area]
            name=dict(**tag,panel=area)
            for k,measure in [("assigned",sheet["assigned"]),*sheet["cross"].items()]:
                for row in measure["rows"]:
                    assert all(math.isfinite(row[q]) for q in ("strength","vote","end_mode","max_row"))
                    t["measure"].append(dict(**name,prompt=k,**row))
                t["pairs" if k=="assigned" else "crossed"].extend(
                    dict(**name,prompt=k,**u) for u in measure["pairs"])
    if not (p/"result.json").is_file():
        return
    z=results(brief)
    assert get(p/"result.json")==dict(setup=signature(cfg),papers=checks,**z)
    t["verdict"].extend(dict(arm=a,seed=i,**u) for u in z["verdict"])
    t["totals"].extend(dict(arm=a,seed=i,**u) for u in z["totals"])
    n=0
    if (p/"restart.json").is_file():
        assert get(p/"restart.json")==dict(count=len(KINDS),result=digest(p/"result.json"))
        n=len(KINDS)
    t["receipts"].append(dict(arm=a,seed=i,proof=digest(p/"result.json"),replay=n))


def emit():
    if not any(ROOT.glob("v2pinmap*/settings.json")):
        return
    _,panels,locked=frozen()
    t=defaultdict(list)
    common={}
    for i in range(1,4):
        for a in BODIES:
            verify(t,a,i,panels,locked,common)
    print("PINMAP",len(t["fits"]),len(t["common"]),len(t["receipts"]))
    for k,rows in t.items():
        n=900 if k=="steps" else 3200
        for j in range(0,len(rows),n):
            report.output("pinmap_"+k+"_%02d.csv"%(1+j//n),rows[j:j+n])


if __name__=="__main__":
    emit()
