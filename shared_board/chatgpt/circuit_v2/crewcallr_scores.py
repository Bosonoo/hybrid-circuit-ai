"""CREWCALLR. Emit public grades only. No private drafts or model files."""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import crewcallr_run as r
from crewcall_run import c,sha
from test_crewcallr_public import check


def source(p):
    row=report.read(p)
    return row,report.FILES[p.as_posix()]


def build(t,i,a,name):
    d=r.site(Path(),i,a,name)
    present=lambda q:(report.DATA/d/q).is_file()
    tag=dict(seed=i,arm=a,course=name)
    if present("pilot.json"):
        pilot,h=source(d/"pilot.json")
        cfg=pilot["config"]
        assert cfg["script"]==r.scripts()and cfg["seed"]==i and cfg["arm"]==a
        t["pilots"].append(dict(**tag,script=c.seal(cfg["script"]),receipt=h,
            seconds=pilot["seconds"],estimate=pilot["projected"],allow=pilot["allow"],
            gap=pilot["sample"]["gap"],first=pilot["model"],net=cfg["net"],params=cfg["params"]))
    marks=[]
    for j in c.SAVES:
        stage=d/f"step{j}.json"
        if not (report.DATA/stage).exists():break
        v,h=source(stage)
        assert v["file"]==sha((report.DATA/stage).with_suffix(".pt"))and v["step"]==j
        marks.append(v)
        t["snapshots"].append(dict(**tag,receipt=h,**v))
    if not marks:return
    trial=dict(**tag,at=marks[-1]["step"],finished=int(present("fit.json")),
          examined=int(present("exam.json")),verified=int(present("repeat.json")),
          learned="pending",first="pending",again="pending")
    t["attempts"].append(trial)
    if not trial["finished"]:return
    fit,trial["learned"]=source(d/"fit.json")
    cfg=fit["config"]
    assert cfg["seed"]==i and cfg["arm"]==a and cfg["script"]==r.scripts()
    assert len(fit["tape"])==10 and len(fit["curve"])==321
    for v in marks:
        assert v["config"]==c.seal(cfg)
        assert v["curve"]==c.seal(fit["curve"][:1+v["step"]//c.FREQ])
    if not trial["examined"]:return
    z,trial["first"]=source(d/"exam.json")
    assert z["config"]==cfg and z["proof"]["original"]==trial["learned"]
    if not trial["verified"]:return
    again,trial["again"]=source(d/"repeat.json")
    proof=z["proof"]
    assert proof==again["proof"]and again["config"]==cfg and proof["replay"]==c.seal(fit["tape"])
    assert c.marks(fit["curve"],proof["counts"])==proof["decision"]
    allrows=r.z.make(i)
    assert cfg['summary']==r.z.audit(i,allrows)[name] and cfg['version']==name
    trained=r.z.flatten(sorted(set(r.z.chain.from_iterable(allrows[name]))))
    cases=c.deck()+[trained]
    for split,ys in zip((*c.SPLITS,'trained'),cases,strict=True):
        path=proof["cases"][split]
        assert c.tally(ys,path)==proof["counts"][split]
        t["cases"].extend(dict(**tag,split=split,case=j,value=v)for j,v in enumerate(path))
    t["steps"].extend(dict(**tag,**z)for z in fit["curve"])
    t["fits"].append(dict(**{k:v for k,v in cfg.items()if k not in ("script","summary","version")},
         course=name,plan=cfg["summary"]["plan"],order=cfg["summary"]["order"],script=c.seal(cfg["script"]),pilot=fit["pilot"],offset=fit["offset"],tape=proof["replay"],
         resume=10,spent=sum(fit["seconds"]),seconds=fit["elapsed"],exam=z["elapsed"],
         repeat=again["elapsed"],gap=proof["checks"]["gap"]))


def emit():
    t=defaultdict(list)
    for name in r.z.VERSIONS:
        for a in ("rc","gru"):
            for i in (1,2,3):build(t,i,a,name)
    check(t)
    for name,values in t.items():
        for j in range(0,len(values),1000):
            report.output("crewcallr_%s_%03d.csv"%(name,j//1000+1),values[j:j+1000])
    print("CREWCALLR",len(t["fits"]),len(t["cases"]),len(t["decisions"]))


if __name__=="__main__":emit()
