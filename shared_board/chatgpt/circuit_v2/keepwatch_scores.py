"""KEEPWATCH. Regenerate compact training receipts, every decision and panel results."""
import sys
from collections import defaultdict
from pathlib import Path
import math
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import keepwatch_run as run
import keepwatch_cases as c
import torch


def checked(p,i,get):
    cfg=get(p/"settings.json")
    assert cfg["torch"].split("+")[0]==str(torch.__version__).split("+")[0]
    assert cfg==dict(run.config(i),torch=cfg["torch"])
    return cfg,run.digest(p/"settings.json")


def collect(h,i,get,t):
    p=run.folder(h,i)
    if not (p/"settings.json").exists():
        return
    cfg,seal=checked(p,i,get)
    base=dict(seed=i,setup=seal)
    t["setup"].append(dict(**base,torch=cfg["torch"],split=cfg["split"],atlas=cfg["atlas"],
        dimension=cfg["dimension"],reference=cfg["reference"],threshold=cfg["threshold"],
        updates=cfg["learning"],batch=cfg["batch"],ticks=cfg["ticks"],lr=cfg["learning_rate"],
        clip=cfg["clip"],objective=cfg["loss"],optimizer=cfg["optimizer"],**cfg["files"]))
    first=None
    for phase,start,end in (("pre",1,run.END),("fit",run.START+1,c.STEPS)):
        file=p/(phase+".json")
        if not file.is_file():
            return
        train=get(file)
        assert train["seal"]==seal and train["contact"]==run.digest(file.with_suffix(".pt"))
        steps=train["steps"]
        assert [(x["step"],x["arm"]) for x in steps]==[(n,k) for n in range(start,end+1) for k in run.FRAME]
        proof=train["proof"]
        if phase=="pre":
            first=train
        else:
            assert first["proof"]==proof
            overlap=(run.END-run.START)*len(run.FRAME)
            assert first["steps"][-overlap:]==steps[:overlap]
        for row in steps:
            assert all(math.isfinite(row[n]) and row[n]>=0 for n in ["loss","norm"])
            t["training"].append(dict(seed=i,phase=phase,**row))
        for k in run.FRAME:
            t["replay"].append(dict(**base,arm=k,phase=phase,first=start,last=end,seconds=train["seconds"],
                saved=run.START if phase=="pre" else c.STEPS,weights=train["saved"][k]["model"],
                states=cfg["states"][k],coefficients=cfg["counts"][k],contact=train["contact"],
                proof=proof["teacher"],tail=proof["tail"][k]["model"],moments=proof["tail"][k]["optimizer"]))
    docs={}
    for panel in c.FAMILIES:
        if not (p/(panel+".json")).is_file():
            continue
        block=get(p/(panel+".json"))
        assert block["family"]==panel and block["fit"]==run.digest(p/"fit.json")
        assert sorted((q["arm"],q["j"]) for q in block["rows"])==sorted(
            (k,j)for k in run.ALL for j in range(c.N))
        assert len({z["paired"] for z in block["rows"]})==c.N
        for q in block["rows"]:
            j=q["j"]
            assert q["family"]==panel and q["paired"]==c.stamp(c.sample(j,panel))
            assert q["change"]<=q["render"]<=q["observed"]<=c.T
            assert 0<=min(q["same"],q["changed"],q["exchange"]) and max(
                q["same"],q["changed"],q["exchange"])<1<<c.T
            t["cases"].append(dict(seed=i,**q))
        docs[panel]=block
    receipt=run.final(p,seal,docs) if (p/"result.json").exists() else None
    replayed=int((p/"restart.json").exists())
    if receipt:
        assert receipt==get(p/"result.json")
    if replayed:
        assert receipt and get(p/"restart.json")==dict(result=run.digest(p/"result.json"),signals=receipt["signals"])
    for panel,block in docs.items():
        for r in run.tally(block["rows"]):
            t["panels"].append(dict(**base,**r,voltage=block["voltage"],complete=int(bool(receipt)),replay=replayed))
    if receipt:
        for arm,passed in receipt["arms"].items():
            t["summary"].append(dict(**base,arm=arm,panels=len(docs),signals=receipt["signals"],replay=replayed,
                success=passed,qualified=int(passed and replayed)))


def emit():
    assert not sys.flags.optimize
    t=defaultdict(list)
    for i in (1,2,3):
        collect(report.DATA,i,lambda p:report.read(p.relative_to(report.DATA)),t)
    for k,rows in t.items():
        for a in range(0,len(rows),1536):
            name="keepwatch_"+k+"_%02d.csv"%(1+a//1536)
            report.output(name,rows[a:a+1536])
            assert (report.HERE/"metrics"/name).stat().st_size<940000
    print("KEEPWATCH",[(k,len(v))for k,v in t.items()])


if __name__=="__main__":
    emit()
