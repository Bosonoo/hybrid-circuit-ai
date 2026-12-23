"""CASTING, with the exact SAMEWINDOW turn/withdrawal accounting."""
from collections import defaultdict
from pathlib import Path
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import casting_visit as trial
import samewindow_scores as prior
import report
from casting_build import location, FAMILY, stamp, digest, files, air, pack


def inspect(h,a,i,t):
    def get(path):
        return report.read(path.relative_to(h))
    p=location(h,a,i)
    if not (p/"verified.json").exists():return
    fit=dict(actor=a,seed=i)
    cfg=get(p/"settings.json")
    setup=digest(p/"settings.json")
    build=get(p/"built.json")
    v=get(p/"verified.json")
    assert (a,i,files())==(cfg["actor"],cfg["seed"],cfg["files"])
    assert build["setup"]==setup
    assert v==dict(**build,files=stamp(files()),content=cfg["content"])
    assert build["exact"] or i>1
    if build["exact"]:
        before=pack.folder(h,a,i)/"settings.json"
        old=get(before)
        assert digest(before)==build["original"]
        for k in ("content","font"):assert cfg[k]==old[k]
        assert cfg["checks"]==old["control"]
    params=get(p/"teach/settings.json")
    log=get(p/"teach/spell.json")
    assert log["flat"]==cfg["origins"]["contact"]
    assert params["actor"]==a and params["seed"]==i
    assert params["steps"]==log["samples"][-1]["step"]
    for sample in log["samples"]:
        t["steps"].append(dict(**fit,**sample))
    q=p/"visits"
    full=(q/"result.json").is_file()
    repeated=(q/"restart.json").is_file()
    judged=(q/"checked.json").is_file()
    receipt=get(q/"checked.json") if judged else None
    before=air.folder(h,a,i)
    if judged:
        assert repeated and receipt["main"]==digest(q/"restart.json")
        refs=receipt["reference"]
        assert len(refs)==16 or (i>1 and not refs)
        for j,ref in enumerate(refs):
            assert digest(air.file(before,j))==ref
            assert get(air.file(before,j))["score"]==get(air.file(q,j))["score"]
    t["packs"].append(dict(**fit,setup=setup,proof=digest(p/"verified.json"),
          **{k:cfg[k] for k in ("arrays","size","content","font","checkpoint")},
          **cfg["origins"],exact=build["exact"],original=build["original"],
          compared=len(refs) if judged else -1,judged=int(judged),
          lesson=digest(p/"teach/settings.json"),steps=params["steps"],
          batch=params["batch"],rate=params["rate"],clip=params["clip"],
          runner=stamp(files())))
    if not (q/"settings.json").is_file():return
    settings=get(q/"settings.json")
    assert settings==trial.admit(h,a,i)
    seal=stamp(settings)
    rows,res=air.collect(q,seal,get)
    if (q/"first.json").exists():
        assert get(q/"first.json")==[digest(air.file(q,j))for j in pack.FIRST]
    if full:
        assert len(rows)==16 and res==get(q/"result.json")
    if repeated:
        assert full and get(q/"restart.json")==dict(result=digest(q/"result.json"),
                 setup=seal,indices=list(reversed(range(16))))
    stats=[]
    for row in rows:
        s=prior.details(row)
        j=s["j"]
        f=air.file(q,j)
        t["visits"].append(dict(**fit,**s,record=digest(f),save=get(f)["snapshot"],
                     settings=seal,replay=int(repeated)))
        for k,what in (("actions","turns"),("withdrawal","probes"),("entries","entries")):
            t[what].extend(dict(**fit,j=j,**r)for r in row[k])
        stats.append(s)
    if not stats:return
    sums={k:sum(s[k] for s in stats) for k,v in stats[0].items()
             if k not in ("j","cut") and type(v)is int}
    if full:
        assert all(sums[k]==res["groups"][k]for k in air.KEYS)
    t["summary"].append(dict(**fit,**sums,n=len(stats),complete=int(full),
             replay=int(repeated),passed=int(repeated and res["groups"]["passed"]),settings=seal))


def emit():
    assert not sys.flags.optimize
    t=defaultdict(list)
    for i in (1,2,3):
        for a in FAMILY:
            inspect(report.DATA.resolve(),a,i,t)
    for k,rows in t.items():
        assert all(type(x) in (int,float,bool) or
              (type(x)is str and re.fullmatch(r"[a-zA-Z0-9_]{0,64}",x))
              for row in rows for x in row.values())
        name="casting_"+k+".csv"
        report.output(name,rows)
        assert (report.HERE/"metrics"/name).stat().st_size<940000
    for s in t["summary"]:
        print(s["actor"],s["seed"],*(s[k]for k in
            "n selected sent correct ordinary success unsafe replay passed".split()))


if __name__=="__main__":emit()
