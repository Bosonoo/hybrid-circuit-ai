"""MIDCLAUSER. Publish alarms, controls, event-level masses and replay proofs. No story text."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import midclauser_run as r
from midclauser_run import c,m,signature,take,digest
import report
import numpy as np


def audit(t,a,i):
    p=r.folder(a,i)
    if not (p/"settings.json").is_file():
        return
    cfg=take(p/"settings.json")
    s=r.spec(a,i)
    alphabet=r.old.Tokenizer.from_file(str(r.H/"v2books/edition1/alphabet.json"))
    wire=c.wiring(lambda ids:alphabet.decode([k-8 for k in ids]))
    assert cfg==dict(s,wiring=signature(wire.tolist()))
    setup=dict(actor=a,seed=i)
    row=dict(**setup,setup=signature(cfg),origin=s["settings"],body=s["body"],
        panel=s["replay"],code=signature(s["scripts"]),wiring=cfg["wiring"],
        again=int((p/"restart.json").is_file()),done=int((p/"result.json").is_file()))
    t["sources"].append(row)
    fixed=take(r.parent.folder(a,i)/"result.json")["held"]["trials"]
    refs={(e["panel"],e["draw"],e["j"]):e for e in fixed if e["arm"]=="fixed"}
    for v in m.HELD:
        if not (p/(v+".json")).is_file():
            assert not row["done"]
            continue
        z=take(p/(v+".json"))
        assert len(z["rows"])==2*r.g.N*len(c.ARMS)
        seen=set()
        assert z["draws"]==take(r.first_run.folder(a,i)/(v+".json"))["draws"]
        originals={(l["draw"],l["j"]):l for l in take(r.first_run.folder(a,i)/(v+".json"))["rows"] if l["arm"]=="both"}
        for y in z["channels"]:
            q=p/(v+str(y["draw"])+".npy")
            arr=np.load(q,allow_pickle=False)
            assert arr.shape==(y["rows"],26) and r.checksum(arr)==y["projection"]
            t["channels"].append(dict(**setup,panel=v,**y))
        for x in z["rows"]:
            k=(x["panel"],x["draw"],x["j"])
            assert k[0]==v and (*k,x["arm"]) not in seen and x["arm"] in c.ARMS
            seen.add((*k,x["arm"]))
            match=refs[k]
            for col in ("book","signals","locations","rivals","extra","words","point","valid"):
                assert x[col]==match[col]
            if x["arm"]=="both":
                assert x==originals[x["draw"],x["j"]]
            assert x["hit"]==x["noticed"]*(1-x["prior"])
            assert x["net"]==x["hit"]*(1-x["unchanged"])
            t["visits"].append(dict(**setup,**x))
        for trace in z["draws"]:
            t["draws"].append(dict(**setup,panel=v,receipt=digest(p/(v+".json")),**trace))
    if row["done"]:
        doc=take(p/"result.json")
        assert doc==r.combine(p,cfg)
        if row["again"]:
            q=take(p/"restart.json")
            assert q==dict(result=digest(p/"result.json"),settings=digest(p/"settings.json"),
                     trials=doc["trials"],panels=doc["sources"],ticks=q["ticks"])
        for name,totals in doc["summary"].items():
            t["alarms"].append(dict(**setup,arm=name,**totals,met=doc["qualified"],
                replayed=row["again"],accepted=row["again"]*doc["qualified"],receipt=digest(p/"result.json")))
    for trial in sorted(p.glob("*/begin.json")):
        folder=trial.parent
        start=take(trial)
        done=folder/"completed.json"
        failed=folder/"stopped.json"
        success=done.is_file()
        stop=failed.is_file()
        assert not (success and stop)
        result=take(done) if success else take(failed) if stop else {}
        if success:
            assert result["begin"]==digest(trial) and result["result"]==digest(p/"result.json")
            assert result["settings"]==digest(p/"settings.json") and result["samples"]==digest(folder/"samples.jsonl")
        t["runtime"].append(dict(**setup,again=start["again"],attempt=start["attempt"],
            done=int(success),stopped=int(stop),elapsed=result.get("seconds",-1),
            ticks=result.get("ticks",-1),entry=digest(trial),exit_receipt=signature(result)))


def emit():
    t=defaultdict(list)
    for a in r.PARENTS:
        for i in (1,2,3):
            audit(t,a,i)
    for name,w in t.items():
        for j in range(0,len(w),780):
            f="midclauser_"+name+"_%02d.csv"%(j//780+1)
            report.output(f,w[j:j+780])
            assert (report.HERE/"metrics"/f).stat().st_size<940000
    print("MIDCLAUSER",len(t["sources"]),len(t["visits"]),len(t["alarms"]))


if __name__=="__main__":
    emit()
