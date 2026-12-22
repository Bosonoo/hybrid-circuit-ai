"""DUPLEX. Score documents from their individual stop and spelling outcomes."""
from pathlib import Path
from collections import defaultdict
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import duplex_run as r
from duplex_run import c,signature,digest


def compact(bits):
    return int(sum(int(k)<<j for j,k in enumerate(bits)))


def count_panel(tag,t,k,order,pairs,summary):
    for arm in order:
        result=pairs[arm]
        assert set(result)=={"exact","opposite","tie","side"}
        matrices={m:np.asarray(data) for m,data in result.items()}
        assert all(x.shape==(128,6) and np.isin(x,[0,1]).all() for x in matrices.values())
        assert not (matrices["opposite"]&matrices["exact"]).any()
        assert not (matrices["tie"]&matrices["exact"]).any()
        for j in range(c.TEST):
            row={m:compact(x[2*j:2*j+2].flatten()) for m,x in matrices.items()}
            t["pairs"].append(dict(**tag,panel=k,arm=arm,j=j,**row))
        score=summary["score"][arm]
        assert score["both"]==sum(1 for v in matrices["exact"].reshape(-1,12) if v.all())
        t["panels"].append(dict(**tag,panel=k,arm=arm,**score))
    t["test"].append(dict(**tag,panel=k,before=summary["eligible"],donor=summary["transferred"],
                           passed=summary["qualified"],gain=summary.get("gain",0)))


def fit(t,tag,root,mode,name,cfg,config_hash,get):
    f=root/(mode+".json")
    if not f.exists():
        return
    info=get(f)
    assert info["settings"]==config_hash and info["mode"]==mode
    assert info["file"]==digest(root/(mode+".pt"))
    assert info["flat"]!=cfg["initial"] and len(info["samples"])==14
    assert info["samples"][-1]["step"]==c.UPDATES
    t["work"].append(dict(**tag,arm=name,seconds=info["seconds"],weights=cfg["weights"],
           initial=cfg["initial"],learned=info["flat"],receipt=digest(f)))
    for x in info["samples"]:
        t["training"].append(dict(**tag,arm=name,**x))


def inspect(t,h,a,i,kind,get,rev=None):
    u=r if rev is None else rev
    p=u.folder(h,a,i,kind)
    if not (p/"settings.json").exists():
        return
    cfg=get(p/"settings.json")
    tag=dict(actor=a,seed=i,reader=kind)
    original=r.config(a,i,kind,cfg["inputs"])
    assert cfg==(original if rev is None else rev.config(original))
    assert cfg["steps"]==768 and cfg["batch"]==48 and cfg["contacts"]==6144
    keys=c.SETS if rev is None else rev.c.PANELS
    variants=c.ARMS if rev is None else rev.c.ARMS
    modes=c.MODES if rev is None else rev.c.FITS
    t["setups"].append(dict(**tag,salt=c.SALT,deck=cfg.get("revision",cfg["lock"]),
               weights=cfg["weights"],step=cfg["steps"],trials=cfg["batch"],
               slots=2*cfg["words"],values=cfg["contacts"],ordered=cfg["schedule"],
               data=cfg["inputs"]["sha256"],record=signature(cfg)))
    for m in modes:
        name=rev.TAGS[m] if rev else m
        fit(t,tag,p/m if rev else p,name,m,cfg,signature(cfg),get)
    aggregates={}
    for k in keys:
        path=p/(k+"_items.json")
        if not path.exists():
            continue
        x=get(path)
        assert x["config"]==signature(cfg) and x["panel"]==k and x["lock"]==u.LOCK
        observed=x["modes"]
        assert set(observed)==set(variants)
        if rev:
            summary=rev.panel(observed,k)
            if k!="blind":
                previous=get(r.folder(h,a,i,kind)/(k+"_items.json"))
                assert observed["base"]==previous["modes"]["signed"]
        else:
            summary=r.summarize(observed)
            summary["qualified"]=int(summary["gate"] and summary["score"]["signed"]["both"]>=(36 if k=="regular" else 24))
        aggregates[k]=summary
        count_panel(tag,t,k,variants,observed,summary)
    if (p/"result.json").exists():
        done=get(p/"result.json")
        assert done["settings"]==signature(cfg) and done["scores"]==aggregates
        assert done["evaluations"]=={k:digest(p/(k+"_items.json")) for k in keys}
        assert done["fits"]=={m:digest(p/m/(rev.TAGS[m]+".json") if rev else p/(m+".json")) for m in modes}
        passed=int(all(aggregates[k]["qualified"] for k in keys if k not in ("brief","length")))
        assert done["passed"]==passed
        restarted=int((p/"restart.json").exists())
        if restarted:
            assert get(p/"restart.json")==dict(result=digest(p/"result.json"),verified=1)
        t["summary"].append(dict(**tag,restarted=restarted,passed=passed,qualified=restarted*passed,
                **{k:aggregates[k]["score"]["joint" if rev else "signed"]["both"] for k in keys}))


def tables(rev=None):
    name="duplexr" if rev else "duplex"
    t=defaultdict(list)
    for i in (1,2,3):
        for a in c.GROUPS:
            for kind in c.READERS if a=="barebriefbase" else ("local",):
                inspect(t,report.DATA,a,i,kind,lambda p:report.read(p.relative_to(report.DATA)),rev)
    for k,rows in t.items():
        for z in range(0,len(rows),8000):
            fname=name+"_"+k+"_%02d.csv"%(1+z//8000)
            report.output(fname,rows[z:z+8000])
            assert (report.HERE/"metrics"/fname).stat().st_size<940000
    print(name.upper(),len(t["work"]),len(t["summary"]),len(t["pairs"]))


def emit():
    tables()


if __name__=="__main__":
    emit()
