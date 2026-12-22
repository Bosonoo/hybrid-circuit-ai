"""Public WRITEWAY receipts. No words, frames, parameter tensors or teacher answer strings."""
from collections import defaultdict
from pathlib import Path
import math
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import writeway_run as run
from writeway_cases import ACTORS,FITS,MODES,BATCH,STEPS,LR,lock,signature,score,judge
from book_train import digest


def inspect(h,a,i,get,tables):
    p=run.folder(h,a,i)
    has=lambda k:(p/(k+".json")).is_file()
    fetch=lambda k:get(p/(k+".json"))
    if not has("settings"):
        return
    cfg=fetch("settings")
    setup=digest(p/"settings.json")
    done=has("result")
    replay=has("restart")
    assert not replay or done
    assert (cfg["actor"],cfg["seed"],cfg["course"])==(a,i,"open")
    assert cfg["probes"]==run.LOCK==lock()
    assert (cfg["steps"],cfg["lr"],cfg["batch"])==(STEPS,LR,BATCH)
    for name,value in cfg["code"].items():
        assert digest(Path(__file__).with_name(name+".py"))==value
    subject=dict(writer=a,seed=i)
    tables["settings"].append(dict(**subject,complete=int(done),replayed=int(replay),settings=setup,
        **{k:v for k,v in cfg.items() if k not in ("actor","seed","code","source","schedule")},
        writer_sha=cfg["source"]["sha256"],parent=signature(cfg["source"]),count=cfg["source"]["count"],
        code=signature(cfg["code"]),**cfg["schedule"]))
    if has("check"):
        check=fetch("check")
        assert check["setup"]==setup and len(check["checks"])==8
        for j,row in enumerate(check["checks"]):
            assert row["gap"]<=1.e-5
            tables["parity"].append(dict(**subject,panel="practice",idx=j,**row))
    if not has("fit"):
        assert not done
        return
    rec=fetch("fit")
    assert has("check") and rec["setup"]==setup and set(rec["arms"])==set(FITS)
    assert rec["digest"]==digest(p/"contacts.pt")
    assert len(set(s["pre"] for s in rec["arms"].values()))==1
    for mode in FITS:
        w=rec["arms"][mode]
        trace=w["trace"]
        assert len(trace)==STEPS and trace[0]["first"]==0 and trace[1]["first"]>0
        tables["fit"].append(dict(**subject,mode=mode,setup=setup,before=w["pre"],after=w["final"],
                 state=rec["digest"],fit=digest(p/"fit.json")))
        for n,row in enumerate(trace,1):
            assert row["update"]==n and all(math.isfinite(t) for t in row.values())
            tables["loss"].append(dict(**subject,mode=mode,**row))
    if not done:
        return
    record=fetch("result")
    assert record["trained"]==digest(p/"fit.json") and record["setup"]==setup
    assert record["check"]==digest(p/"check.json")
    assert score(record["rows"])==record["summary"]
    assert judge(record["summary"])==record["decision"]
    if replay:
        assert fetch("restart")==run.repeat(p,record)
    tables["source"].append(dict(**subject,setup=setup,result=digest(p/"result.json"),
        restart=digest(p/"restart.json") if replay else "",inputs=signature(record["inputs"])))
    for row in record["checks"]:
        assert row["gap"]<=1.e-5 and row["batched"]<=1.e-5
        tables["parity"].append(dict(**subject,**row))
    for k in ("summary","decision"):
        for s in record[k]:
            tables[k].append(dict(**subject,**s))
    for r in record["rows"]:
        assert r["mode"] in MODES
        if r["mode"]=="original":
            tables["presentations"].append(dict(**subject,**{k:v for k,v in r.items()
                if k not in ("mode","action","draft","chat","idle","levels")}))
        tables["actions"].append(dict(**subject,**{k:r[k] for k in
             ("panel","idx","mode","action","draft","chat","idle","levels")}))


def emit():
    assert not sys.flags.optimize
    h=report.DATA
    t=defaultdict(list)
    for i in range(1,4):
        for a in ACTORS:
            inspect(h,a,i,lambda p:report.read(p.relative_to(h)),t)
    for k,rows in t.items():
        step=1350 if k=="presentations" else 4100 if k in ("actions","loss") else 1800
        for j in range(0,len(rows),step):
            name="writeway_"+k+"_%02d.csv"%(j//step+1)
            report.output(name,rows[j:j+step])
            assert (report.HERE/"metrics"/name).stat().st_size<940000
    print("WRITEWAY",len(t["settings"]),len(t["fit"]),len(t["actions"]),len(t["source"]))


if __name__=="__main__":
    emit()
