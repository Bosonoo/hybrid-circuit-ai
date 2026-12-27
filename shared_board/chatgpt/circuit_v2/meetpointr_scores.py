"""MEETPOINTR. Check home state, supervised training, independent restart and both exams."""
import sys
from pathlib import Path
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import meetpointr_run as a
from meetpointr_run import s,c,r,g
from education_scores import has,indexed


def collect(t,f,i,m):
    root=a.site(Path(),i,f,m)
    tag=dict(learner=f,seed=i,arm=m)
    snap=[]
    for j in (100,s.STEPS):
        if not has(root/f"step{j}.json"):break
        row,ref=indexed(root/f"step{j}.json")
        assert row["step"]==j and row["file"]==g.sha(report.DATA/root/f"step{j}.pt")
        t["saves"].append(dict(**tag,receipt=ref,**row))
        snap.append(row)
    if not has(root/"fit.json"):return
    fit,key=indexed(root/"fit.json")
    cfg=fit["config"]
    assert all(cfg[k]==v for k,v in tag.items())
    assert len(snap)==2 and cfg["practice"]==c.seal(s.practice())and cfg["exam"]==c.seal(s.cases())
    assert cfg["added"]==4257 and cfg["total"]==512
    assert all(g.sha(Path(__file__).with_name(k+".py"))==v for k,v in cfg["files"].items())
    base,source=indexed(a.old.t.location(Path(),i,f,"constant")/"repeat.json")
    assert cfg["root"]==base["proof"]["last"] and cfg["source"]==source
    for z in snap:
        assert z["history"]==c.seal(fit["rows"][:z["step"]])and z["config"]==c.seal(cfg)
    assert len(fit["rows"])==s.STEPS and fit["rows"][0]["out"]>0 and fit["rows"][1]["drive"]>0
    for v in fit["rows"]:t["training"].append(dict(**tag,**{k:v[k]for k in (
        "step","length","loss","norm","drive","out","after","meeting","travel","verb","first")}))
    item=dict(**tag,step=512,parity=fit["parity"],configuration=c.seal(cfg),practice=cfg["practice"],
              exam=cfg["exam"],prior=cfg["prior"],source=source,root=cfg["root"],initial=cfg["initial"],added=cfg["added"],
              state=cfg["state"],learn=key,seconds=fit["duration"],first="pending",second="pending",
              exam_time=-1.,repeat_time=-1.,done=0,replay=0,tape=c.seal(fit["rows"][100:110]))
    if has(root/"exam.json"):
        exam,k=indexed(root/"exam.json")
        assert exam["config"]==cfg and exam["proof"]["model"]==snap[-1]["weights"]
        item.update(first=k,exam_time=exam["duration"],replay=10)
    if has(root/"repeat.json"):
        back,k=indexed(root/"repeat.json")
        proof=exam["proof"]
        assert back["config"]==cfg and back["proof"]==proof and back["parity"]==exam["parity"]==1
        item.update(second=k,repeat_time=back["duration"],done=1)
        t["old"].extend(dict(**tag,**q)for q in proof["old"])
        for mode in s.TYPES:
            tested=proof["tests"][mode]
            assert tested["panels"]==s.examine(tested["answers"],{})
            before=proof["previous"][mode]
            assert before["panels"]==s.prior.examine(before["answers"],{})
            for deck,z in (("earlier",before),("fresh",tested)):
                t["answers"].extend(dict(**tag,mode=mode,deck=deck,**row)for row in z["answers"])
    t["fits"].append(item)


def emit():
    data=defaultdict(list)
    for f in s.u.p.FAMILIES:
        for i in (1,2,3):
            for m in s.ARMS:collect(data,f,i,m)
    s.check(data)
    for name,rows in data.items():
        amount=100 if name=="answers"else 2500
        for j in range(0,len(rows),amount):
            report.output(f"meetpointr_{name}_{1+j//amount:03d}.csv",rows[j:j+amount])
    print("MEETPOINTR",len(data["fits"]),len(data["checks"]),len(data["decisions"]))
