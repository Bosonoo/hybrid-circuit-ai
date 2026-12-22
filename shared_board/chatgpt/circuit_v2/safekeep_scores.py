"""SAFEKEEP. Check receipts and recompute every control from the recorded scalar evidence."""
from pathlib import Path
import sys
from collections import defaultdict
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import safekeep_run as r
from safekeep_run import H,c,report,signature,digest,read


def recount(d):
    assert d["weights"]["slope"] and len(d["weights"]["full"])==16
    assert len(d["trials"])==1056
    for name in r.EDITIONS:
        rows=[x for x in d["trials"] if x["edition"]==name]
        assert len(rows)==len(r.group(rows))==(96 if name in r.second.TEST else 336)
        for z in rows:
            flags=c.branches(d["weights"]["slope"],z["match"],z["legacy"],z)
            assert z["hard"]==z["reversed"]
            assert all(val==z["ask_"+k] for k,val in flags.items())
        for arm in c.ARMS:
            actual=[c.choice(z,z["ask_"+arm]) for z in rows]
            pair=next(x for x in d["pairs"] if x["arm"]==arm and x["edition"]==name)
            assert pair==dict(edition=name,arm=arm,**c.summary(rows,actual))
            for x in d["totals"]:
                if x["arm"]!=arm or x["edition"]!=name:
                    continue
                task=x["task"]
                sel=[u for z,u in zip(rows,actual,strict=True) if task=="*" or z["event"]==task
                     or task=="primary" and z["event"] in r.grade.PRIMARY]
                assert x==dict(edition=name,arm=arm,task=task,**c.total(sel),verified=signature(sel))
    assert len(d["totals"])==(2*9+4*3)*len(c.ARMS) and len(d["pairs"])==6*len(c.ARMS)


def inspect(out,a,i):
    p=r.folder(H,a,i)
    if not (p/"settings.json").exists():
        return
    s=read(p/"settings.json")
    assert s==r.spec(a,i)
    info=dict(actor=a,seed=i)
    out["configuration"].append(dict(**info,**{k:s[k] for k in
        ("pieces","length","width","rows","threshold","charge","alphabet")},
        code=signature(s["software"]),parents=signature(s["sources"]),config=signature(s)))
    if not (p/"result.json").exists():
        return
    import safekeep_replay
    assert read(p/"adapter.json")==safekeep_replay.version()
    d=read(p/"result.json")
    assert d["config"]==signature(s)
    recount(d)
    ver=r.verify(p,d)
    restored=int((p/"restart.json").is_file())
    if restored:
        assert read(p/"restart.json")==ver
    for name in ("trials","totals","pairs"):
        out[name].extend(dict(**info,**row) for row in d[name])
    w=d["weights"]
    for mode in ("slope","full"):
        out["weights"].extend(dict(**info,mode=mode,position=k,value=x) for k,x in enumerate(w[mode]))
    out["summary"].append(dict(**info,**d["summary"],restored=restored,
          qualified=restored*d["summary"]["passed"],source=ver["result"],rows=ver["repeated"],
          history=d["traces"],comparison=d["other"],practice=w["practice"],crossed=w["course"],
          gain=w["gain"],harm=w["harm"]))


def emit():
    out=defaultdict(list)
    for i in (1,2,3):
        for a in r.PARENTS:
            inspect(out,a,i)
    for k,rr in out.items():
        width=1530 if k=="trials" else 3000
        for idx in range(0,len(rr),width):
            f="safekeep_"+k+"_%02d.csv"%(1+idx//width)
            report.output(f,rr[idx:idx+width])
            assert (report.HERE/"metrics"/f).stat().st_size<940000
    print("SAFEKEEP",len(out["configuration"]),len(out["summary"]),len(out["trials"]))


if __name__=="__main__":
    emit()
