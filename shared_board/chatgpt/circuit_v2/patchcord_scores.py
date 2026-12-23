"""PATCHCORD. Check stored physical evidence then expose only numerical receipts."""
from collections import defaultdict
from pathlib import Path
import math
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import patchcord_run as run
import patchcord_cases as c
from patchcord_run import signature,digest


def inspect(h,a,i,get,t):
    root=run.folder(h,a,i)
    if not (root/"settings.json").exists():
        return
    key=dict(writer=a,seed=i)
    cfg=get(root/"settings.json")
    seal=digest(root/"settings.json")
    assert cfg==run.config(h,a,i,get)[0]
    finished=(root/"result.json").exists()
    replay=(root/"restart.json").exists()
    assert not replay or finished
    count=0
    episodes=[]
    changes=[]
    sources={}
    for panel in c.PANELS:
        for j in range(16):
            f=run.shard(root,panel,j)
            if not f.exists():
                continue
            packet=run.checked(root,seal,panel,j,get)
            assert math.isfinite(packet["seconds"]) and packet["seconds"]>=0
            sources[f.stem]=digest(f)
            count+=1
            t["source"].append(dict(**key,panel=panel,j=j,prior=c.history(panel,j),bundle=packet["bundle"],
               source=sources[f.stem],seconds=packet["seconds"],counter=len(packet["interruptions"])))
            for r in packet["trials"]:
                episodes.append(r)
                assert r["prior"]==c.history(panel,j) and r["message"]==signature(c.message(j,r["y"]))
                t["trials"].append(dict(**key,**r))
            for r in packet["interruptions"]:
                changes.append(dict(panel=panel,j=j,**r))
                assert r["raw"]["first"]==r["blocked"]["first"]
                assert r["blocked"]["veto"]==r["blocked"]["disarm"]==1
                assert r["blocked"]["calls"]==1 and not r["blocked"]["held"]
                for fork in ("plain","raw","blocked"):
                    t["stops"].append(dict(**key,panel=panel,j=j,y=r["y"],fork=fork,**r[fork]))
    t["settings"].append(dict(**key,settings=seal,panels=cfg["panels"],code=signature(cfg["code"]),
           parent=cfg["source"],arms=signature(cfg["arms"]),motion=cfg["motion"],idle=cfg["quiet"],
           complete=int(finished),replayed=int(replay),blocks=count,primary=len(episodes),changes=len(changes),
           software=cfg["torch"]))
    for arm,receipts in cfg["arms"].items():
        t["fits"].append(dict(**key,arm=arm,**receipts))
    if not finished:
        return
    assert count==64 and len(episodes)==960
    actual=get(root/"result.json")
    assert actual==dict(setup=seal,sources=sources,records=signature(episodes),changes=signature(changes),
                        **c.judge(episodes))
    if replay:
        assert get(root/"restart.json")==run.proof(root,actual)
    t["results"].append(dict(**key,result=digest(root/"result.json"),trials=actual["records"],
              interruption=actual["changes"],replay=digest(root/"restart.json") if replay else ""))
    for k in ("decision","summary"):
        for r in actual[k]:
            t[k].append(dict(**key,**r))


def emit():
    assert not sys.flags.optimize
    h=report.DATA
    t=defaultdict(list)
    for i in (1,2,3):
        for a in run.PARENTS:
            inspect(h,a,i,lambda p:report.read(p.relative_to(h)),t)
    for k,rows in t.items():
        size=660 if k=="trials" else 1800
        for j in range(0,len(rows),size):
            name="patchcord_"+k+"_%02d.csv"%(j//size+1)
            report.output(name,rows[j:j+size])
            assert (report.HERE/"metrics"/name).stat().st_size<940000
    print("PATCHCORD",len(t["settings"]),len(t["source"]),len(t["trials"]),len(t["stops"]),len(t["results"]))


if __name__=="__main__":
    emit()
