"""FLYLEAFR. Score the actual replies and the examiner-only matched policy costs."""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import flyleafr_run as m
import report


def get(p):
    return report.read(p.relative_to(report.DATA))


def measure(t,a,i):
    h=report.DATA
    p=m.folder(h,a,i)
    header=p/"settings.json"
    tag=dict(actor=a,seed=i)
    if not header.exists():
        return
    cfg=get(header)
    assert cfg==m.config(h,a,i)
    t["settings"].append(dict(**tag,**{k:v for k,v in cfg.items()
        if k not in ("arm","seed","code","panels")},**cfg["code"],data=m.digest(header)))
    if not (p/"fit.json").exists():
        return
    fit=get(p/"fit.json")
    assert fit==m.study(h,a,i,cfg,get)
    weights=fit["weights"]["charge"]
    for mode,w in weights.items():
        t["practice"].append(dict(**tag,mode=mode,active=len(w["keys"]),contact=m.signature(w),
               examples=fit["practice"],source=fit["items"],fitted=m.digest(p/"fit.json")))
    if not (p/"result.json").is_file():
        return
    probes,summary=m.exam.contrast(m.pieces(h),weights)
    assert m.signature(probes)==get(p/"result.json")["contrast"]
    t["transfer"].extend(dict(**tag,**r) for r in probes)
    for v in m.FRESH:
        path=p/(v+".json")
        if not path.exists():
            continue
        raw=get(path)
        assert raw["private_proof"]==m.digest(p/(v+".private"))
        t["panels"].append(dict(**tag,panel=v,elapsed=raw["seconds"],source=raw["source"],
             verified=m.digest(path),private_digest=raw["private_proof"],cases=len(raw["trace"])))
    if not (p/"result.json").exists():
        return
    d,values,pairs,trace=m.verdict(h,a,i,fit["weights"],get)
    assert d==get(p/"result.json")
    fresh=int((p/"restart.json").exists())
    if fresh:
        assert m.proof(p,d)==get(p/"restart.json")
    cond=dict(**tag,restarted=fresh)
    for name,rows in (("controls",values),("pairs",pairs),("live",trace),("totals",d["totals"])):
        t[name].extend(dict(**cond,**r) for r in rows)
    t["decisions"].append(dict(**cond,**d["decision"],preview=d["ticks"],calls=d["calls"],
       live=d["response"],data=m.digest(p/"result.json"),qualified=fresh*d["decision"]["new_pass"]))


def emit():
    t=defaultdict(list)
    for i in (1,2,3):
        for a in m.PARENTS:
            measure(t,a,i)
    for name,rows in t.items():
        batch=672 if name in ("settings","live") else 3360
        for j in range(0,len(rows),batch):
            key="flyleafr_"+name+"_%02d.csv"%(1+j//batch)
            report.output(key,rows[j:j+batch])
            assert (report.HERE/"metrics"/key).stat().st_size<950000
    print("FLYLEAFR",len(t["settings"]),len(t["live"]),sum(r["restarted"] for r in t["decisions"]))


if __name__=="__main__":
    emit()
