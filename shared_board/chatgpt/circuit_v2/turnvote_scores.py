"""TURNVOTE. Recompute every held judgment, including failed controls and partial fits."""
from pathlib import Path
import sys
from collections import defaultdict
import math
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import turnvote_run as run
from turnvote_run import signature,p,cell,digest,cases


def load(path):
    return report.read(path.relative_to(report.DATA))


def coordinates():
    return [(k,0) for k in ("original","extended")]+[(k,i) for i in (1,2,3) for k in cell.MODES]


def extract(k,i,ids):
    q=run.folder(report.DATA,k,i)
    name=dict(mode=k,seed=i)
    source=dict(**name,settings="",fit="",result="",repeated="",weight="",checkpoint="",
                seconds=-1.,repeat_seconds=-1.,rows=0,batch_error=-1.,n=0)
    events=defaultdict(list)
    if not (q/"settings.json").exists():
        return None
    def grab(stem):
        path=q/(stem+".json")
        return load(path) if path.exists() else None
    cfg=grab("settings")
    assert cfg==run.setup(k,i,ids)
    settings=source["settings"]=digest(q/"settings.json")
    events["settings"].append(dict(**name,**{k:v for k,v in cfg.items() if k not in ("seed","mode","scripts","overlap")},
         **cfg["overlap"],sources=signature(cfg["scripts"])))
    totals=None
    fit=grab("fit")
    if fit is not None:
        assert fit["settings"]==settings
        assert fit["coefficients"]==dict(original=69633,extended=69633,electrical=68962,sorted=68962,gru=69253)[k]
        assert len(fit["loss"])==cfg["updates"]
        assert bool(fit["checkpoint"])==(k in cell.MODES)
        if k=="original":
            assert fit["parameters"]==p.reference.model()[1]
        for j,(n,b,g,t) in enumerate(fit["loss"],1):
            assert j==n and 0<=t<=cfg["batch"] and math.isfinite(g) and math.isfinite(b) and g>=0 and b>=0
            events["training"].append(dict(**name,update=n,bce=b,norm=g,correct=t))
        source.update(fit=digest(q/"fit.json"),weight=fit["parameters"],
                      checkpoint=fit["checkpoint"],n=fit["coefficients"])
        d=grab("result")
        if d is not None:
            assert d["fit"]==source["fit"] and 0<=d["batch_check"]<1.e-4
            totals,rows=p.analyse(ids,d["drives"])
            assert signature(rows)==d["table"] and totals==d["counts"]
            events["pairs"]=[dict(**name,**r) for r in rows]
            events["drives"]=[dict(**name,j=j,decision=a) for j,a in enumerate(d["drives"])]
            source.update(result=digest(q/"result.json"),rows=len(rows),batch_error=d["batch_check"])
            replay=grab("restart")
            if replay is not None:
                assert replay==run.receipt(q,d)
                source["repeated"]=digest(q/"restart.json")
            for file,field in (("time","seconds"),("repeat","repeat_seconds")):
                clock=grab(file)
                if clock is not None:
                    assert clock["result"]==source["result"] and clock["seconds"]>0.
                    source[field]=clock["seconds"]
    events["sources"]=[source]
    return totals,int(bool(source["repeated"])),events


def emit():
    tables=defaultdict(list)
    by={}
    ids=p.tape()
    for k,i in coordinates():
        row=extract(k,i,ids)
        if row is None:
            continue
        scores,ok,data=row
        if scores is not None:
            by[k,i]=(scores,ok)
        for key,v in data.items():
            tables[key].extend(v)
    for (k,i),(a,yes) in by.items():
        ready=int(k in ("electrical","gru") and yes and all(z in by and by[z][1] for z in
           (("sorted",i),("original",0),("extended",0))))
        gate=p.gate(a,by["sorted",i][0],by["original",0][0]) if ready else -1
        tables["summary"].append(dict(mode=k,seed=i,**a,replayed=yes,ready=ready,gate=gate))
    for topic,rows in tables.items():
        for j in range(0,len(rows),3600):
            file="turnvote_"+topic+"_%02d.csv"%(1+j//3600)
            report.output(file,rows[j:j+3600])
            assert (report.HERE/"metrics"/file).stat().st_size<940000
    print("TURNVOTE",len(tables["sources"]),len(tables["summary"]),len(tables["pairs"]))


if __name__=="__main__":
    emit()
