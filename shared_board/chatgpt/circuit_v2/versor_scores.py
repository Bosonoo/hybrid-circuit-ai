"""VERSOR. Reconstruct role and question scores from both lessons."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import versor_run as run
import verso_run as parent
from versor_run import fit,task,edit,ex,signature,digest,read,DOUBLES
import report


def get(p):
    return report.read(p.relative_to(report.DATA))


def inspect(t,h,a,i,k):
    p=fit.folder(h,a,i,k)
    if not (p/"settings.json").is_file():
        return
    tag=dict(actor=a,seed=i,course=k)
    cfg=get(p/"settings.json")
    assert fit.config(h,a,i,k,get)==cfg
    t["settings"].append(dict(**{j:x for j,x in cfg.items() if j not in ("code","changed")},
            **cfg["code"],**cfg["changed"],setup=digest(p/"settings.json")))
    blocks={}
    original=run.orig.folder(h,a,i,k)
    first=parent.folder(h,a,i,k)
    for kind in edit.KINDS:
        if kind in ex.MODES and (p/(kind+".json")).exists():
            ref=get(p/(kind+".json"))
            assert ref["arm"]==kind and ref["settings"]==signature(cfg) and ref["replay"]
            t["fit"].append(dict(**tag,kind=kind,**{j:x for j,x in ref.items() if j not in ("stats","arm")},
                                  file=digest(p/(kind+".json"))))
            t["steps"].extend(dict(**tag,kind=kind,**r) for r in ref["stats"])
        for suite in edit.SUITES:
            path=p/(kind+"_"+suite+".json")
            if not path.is_file():
                continue
            body=get(path)
            blocks[kind,suite]=body
            t["pairs"].extend(dict(**tag,kind=kind,suite=suite,**r) for r in body["data"])
            t["controlled"].append(dict(**tag,kind=kind,suite=suite,**ex.diagnostic(body["data"]),
                                    fit=body["fit"],record=digest(path)))
    if len(blocks)<6 or not (p/"result.json").is_file():
        return
    result=get(p/"result.json")
    assert result==fit.compile_result(p,cfg,blocks,original,get)
    if not (p/"restart.json").exists():
        return
    assert get(p/"restart.json")==dict(source=digest(p/"result.json"),checked=result["samples"],count=1152)
    q=run.folder(h,a,i,k)
    if not (q/"settings.json").exists():
        return
    audit=get(q/"settings.json")
    assert audit==run.config(h,a,i,k,get)
    t["reading"].append(dict(**audit,file=digest(q/"settings.json")))
    results=[]
    for v in task.SPLIT:
        for d in DOUBLES:
            path=q/(v+str(d)+".json")
            if not path.is_file():
                continue
            b=get(path)
            assert (b["panel"],b["draw"])==(v,d) and b["proof"]==digest(path.with_suffix(".private"))
            old=run.source.item(run.source.folder(h,a,i,k),v,d)
            src=parent.ending.original(h,a,i,k)/(v+".json")
            assert get(old)["proof"]==digest(old.with_suffix(".private"))
            assert get(src)["proof"]==digest(src.with_suffix(".private"))
            labels=read(old.with_suffix(".private"))
            docs=read(src.with_suffix(".private"))
            before=parent.c.records(v,d,docs,labels)
            assert signature(before)==get(old)["trials"]
            assert parent.score(v,d,docs,labels,before,read(path.with_suffix(".private")))==b["data"]
            t["traces"].append(dict(**tag,panel=v,draw=d,opening=digest(src),prior=digest(old),
                    recorded=b["proof"],read=digest(path)))
            prior=first/path.name
            assert digest(prior)==b["source"]
            assert b["deltas"]==run.changes(get(prior)["data"],b["data"])
            for key in ("data","contact","deltas"):
                t[key].extend(dict(**tag,**r) for r in b[key])
            results.append(b)
    if len(results)<4 or not (q/"result.json").exists():
        return
    doc=get(q/"result.json")
    prev=get(first/"result.json")["scores"]
    assert doc==run.finish(results,digest(q/"settings.json"),result["pairs"],prev)
    reboot=int((q/"restart.json").is_file())
    for key in ("scores","visibility","changes"):
        t[key].extend(dict(**tag,restart=reboot,**r) for r in doc["deltas" if key=="changes" else key])
    out=doc["preliminary"]
    if reboot:
        receipt=get(q/"restart.json")
        assert receipt==run.proof(q,doc,result["pairs"],prev)
        out=receipt["decision"]
    t["decisions"].append(dict(**tag,restart=reboot,**out,file=digest(q/"result.json")))


def emit():
    t=defaultdict(list)
    for i in (1,2,3):
        for k in parent.COURSES:
            for a in parent.PARENTS:
                inspect(t,report.DATA,a,i,k)
    for key,values in t.items():
        n=dict(data=3800,contact=1600,pairs=1800,steps=760,settings=80,reading=96).get(key,1300)
        for j in range(0,len(values),n):
            name="versor_"+key+"_%02d.csv"%(j//n+1)
            report.output(name,values[j:j+n])
            assert (report.HERE/"metrics"/name).stat().st_size<950000
    print("VERSOR",len(t["settings"]),len(t["fit"]),len(t["controlled"]),len(t["decisions"]))


if __name__=="__main__":
    emit()
