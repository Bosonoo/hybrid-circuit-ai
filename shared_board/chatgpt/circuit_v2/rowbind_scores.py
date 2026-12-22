"""ROWBIND. Reconstruct each paired score from the strongest word and spelling receipts."""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import rowbind_trace as trace
import rowbind_fit as fit
from rowbind_fit import (t,former,PARENTS,signature,digest)


def get(p):
    return report.read(p.relative_to(report.DATA))


def inspect(table,h,a,i):
    p=fit.folder(h,a,i)
    if not (p/"settings.json").exists():
        return
    tag=dict(actor=a,seed=i)
    cfg=get(p/"settings.json")
    assert cfg==fit.config(h,a,i,get)
    simple={k:v for k,v in cfg.items() if not isinstance(v,dict)}
    table["settings"].append(dict(**simple,record=digest(p/"settings.json"),config=signature(cfg)))
    for name,group in cfg.items():
        if isinstance(group,dict):
            table["code"].extend(dict(**tag,category=name,module=k,sha256=v) for k,v in group.items())
    if not (p/"lessons.json").exists():
        return
    lesson=get(p/"lessons.json")
    assert lesson["config"]==signature(cfg) and lesson["exposure"]==signature(fit.schedule(i))
    table["course"].append(dict(**tag,**lesson,record=digest(p/"lessons.json")))
    ref=former.folder(h,a,i,"open")
    results={}
    for mode in t.ARMS:
        path=ref if mode=="reference" else p
        who="real" if mode=="reference" else mode
        log=path/(who+".json")
        if not log.exists():
            continue
        info=get(log)
        assert info["settings"]==signature(get(path/"settings.json"))
        assert info["arm"]==who and info["replay"] and info["stats"][-1]["step"]==768
        for key,n in (("early","0100"),("checkpoint","0768")):
            assert info[key]==digest(path/(who+n+".pt"))
        table["fits"].append(dict(**tag,mode=mode,record=digest(log),
                   **{k:v for k,v in info.items() if k!="stats"}))
        for step in info["stats"]:
            z=dict(address=-1.)
            z.update(step)
            table["progress"].append(dict(**tag,mode=mode,**z))
        for suite in t.STUDY:
            file=p/(mode+"_"+suite+".json")
            if not file.exists():
                continue
            proof=get(file)
            assert proof["fit"]==digest(log)
            results[mode,suite]=proof
            measures=proof["data"]
            tag2=dict(**tag,mode=mode,suite=suite)
            table["trace"].extend(dict(**tag2,**z) for z in trace.inspect(suite,measures))
            table["pair"].extend(dict(**tag2,**r) for r in measures)
            table["panel"].append(dict(**tag2,**t.v.diagnostic(measures),source=digest(file)))
    if not (p/"result.json").exists():
        return
    record=get(p/"result.json")
    assert record==fit.completed(p,cfg,ref,results,lesson,get)
    repeated=int((p/"restart.json").exists())
    if repeated:
        assert get(p/"restart.json")==fit.repeat(p,record)
    for line in record["grades"]:
        table["grades"].append(dict(**tag,**line,verified=repeated,
                       file=digest(p/"result.json"),proof=record["scores"]))


def emit():
    table=defaultdict(list)
    for i in range(1,4):
        for a in PARENTS:
            inspect(table,report.DATA,a,i)
    for k,rows in table.items():
        for j in range(0,len(rows),1600):
            file="rowbind_"+k+"_%02d.csv"%(j//1600+1)
            report.output(file,rows[j:j+1600])
            assert (report.HERE/"metrics"/file).stat().st_size<950000
    print("ROWBIND",len(table["settings"]),len(table["pair"]),len(table["grades"]))


if __name__=="__main__":
    emit()
