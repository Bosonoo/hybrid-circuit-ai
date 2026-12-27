"""RETURNTRIP. Recompute live and held task scores only after restart and reverse replay."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import returntrip_run as r
from returntrip_run import s,g,c
from education_scores import indexed,has
import report


def collect(t,i,f,a):
    loc=r.location(Path(),i,f,a)
    tag=dict(seed=i,learner=f,arm=a)
    key=next((k for k in ("fit","exam","step100")if has(loc/f"{k}.json")),None)
    if key is None:return
    first,origin=indexed(loc/f"{key}.json")
    if key=="step100":
        t["interrupted"].append(dict(**tag,receipt=origin,step=100,configuration=first["config"]))
        return
    cfg=first["config"]
    assert all(cfg[k]==v for k,v in tag.items())
    assert cfg["stimuli"]==c.seal(s.p.course())
    assert cfg["parent"]==g.sha(r.r.loc(report.DATA,i,f,"separate")/"repeat.json")
    assert all(g.sha(Path(__file__).with_name(n+".py"))==v for n,v in cfg["code"].items())
    entry=dict(**tag,initial=cfg["initial"],parent=cfg["parent"],signature=c.seal(cfg),
               attempted=origin,training=first["seconds"]if key=="fit"else 0.,route="pending",tested=0)
    if key=="fit":
        for j in (100,s.p.STEPS):
            receipt,y=indexed(loc/f"step{j}.json")
            assert receipt["history"]==c.seal(first["rows"][:j])
            assert receipt["config"]==c.seal(cfg)and receipt["file"]==g.sha(report.DATA/loc/f"step{j}.pt")
            t["saves"].append(dict(**tag,receipt=y,**receipt))
        for row in first["rows"]:
            t["training"].append(dict(**tag,**{k:row[k]for k in ("step","norm","loss","size","first","second")}))
    if has(loc/"exam.json"):
        fw,x=indexed(loc/"exam.json")
        assert fw["config"]==cfg
        p=fw["proof"]
        t["exams"].append(dict(**tag,forward=x,seconds=fw["seconds"],digest=c.seal(p),
            replayed=int(has(loc/"repeat.json"))))
    if has(loc/"repeat.json"):
        back,q=indexed(loc/"repeat.json")
        assert back["config"]==cfg and back["proof"]==p
        entry.update(tested=1,route=p["route"])
        t["receipts"].append(dict(**tag,again=q,last=p["last"],seconds=back["seconds"]))
        if a!="fixed":
            t["replay"].append(dict(**tag,again=10,step=s.p.STEPS,proof=c.seal(first["rows"][100:110])))
        for j,gain in enumerate(p["gain"],1):t["positions"].append(dict(**tag,symbol=j,retained=gain))
        for name,z in zip(c.SETS,p["ordinary"],strict=True):
            t["practice"].append(dict(**tag,deck=name,answers=z["hits_answers"],correct=z["hits"],
                                     nll=z["hits_nll"],proof=z["hits_trace"]))
        for m in s.TESTS:
            out=p["output"][m]
            t["routes"].extend(dict(**tag,mode=m,**v)for v in out)
            score=s.score(out,{},p["ordinary"][-1]["hits_answers"])
            assert p["result"][m]==[score[j-1]["through"]for j,_ in s.LIMITS]
    t["admissions"].append(entry)


def emit():
    t=defaultdict(list)
    for f in s.p.FAMILIES:
        for i in (1,2,3):
            for a in s.ARMS:collect(t,i,f,a)
    s.grade(t)
    for k,rows in t.items():
        for j in range(0,len(rows),600):
            report.output(f"returntrip_{k}_{j//600+1:03d}.csv",rows[j:j+600])
    print("RETURNTRIP",len(t["scores"]),t["verdict"])
