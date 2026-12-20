"""Review activity, physical application choice and typed answers from saved records."""
from collections import Counter,defaultdict
from pathlib import Path
from hashlib import sha256
import sys,json,math
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))

import report
from doorway_train import settings as training,signature,digest,WIDTH,N,BATCH,STEPS,THRESHOLD,LOCK
from doorway_run import (ACTIONS,PORTIONS,FAMILIES,KINDS,PANEL,WORDS,CAP,TICKS,settings,grade,
                          subjects,deck,visits,scene_subset,rating)

def exists(p):
    return (report.DATA/p).is_file()


def payload(p):
    return (report.DATA/p).read_bytes()


def array(p):
    return np.load(report.DATA/p,allow_pickle=False)


def examine(t,family,i):
    path=Path("v2doorwayfit"+family+str(i))
    if not exists(path/"result.json"):
        return None
    cfg=report.read(path/"settings.json")
    expected=training(family,i,cfg["identity"])
    expected["engine"]=cfg["engine"]
    assert cfg==expected
    base=report.read(Path("v2spindleafterbare"+family+str(i))/"settings.json")["origin"]
    assert cfg["identity"]["language"]==base
    result=report.read(path/"result.json")
    assert result["settings"]==signature(cfg) and result["repeat"]
    assert len(result["steps"])==STEPS and result["seen"]<=result["cpu"]
    assert digest(report.DATA/path/"readout.npy")==result["file"]
    a=array(path/"readout.npy")
    assert np.isfinite(a).all() and a.dtype==np.float32 and a.shape==(2,3,WIDTH+1)
    y=np.array([d["intent"] for d in deck(False)],dtype=np.int64)
    assert sha256(y.tobytes()).hexdigest()==result["target"]
    arms={}
    for n,arm in enumerate(KINDS):
        head=dict(family=family,seed=i,contact=arm)
        arms[arm]=dict(settings=result["settings"],file=result["file"],kind=arm,
                       weights=sha256(a[n].tobytes()).hexdigest())
        t["fits"].append(dict(**head,model=base["sha256"],core=base["count"],
            hand=cfg["identity"]["optics"]["hand"],vision=cfg["identity"]["optics"]["light"],
            added=cfg["live"],steps=STEPS,practice=N,batch=BATCH,rate=cfg["rate"],decay=cfg["weight"],
            threshold=THRESHOLD,correct=result["correct"][n],total_seconds_shared=result["cpu"],
            practice_seconds=result["seen"],repeat=int(result["repeat"]),measured=result["signal"],
            labels=result["target"],setup=signature(cfg),course=LOCK,output=arms[arm]["weights"],**cfg["source"]))
        for step,v in enumerate(result["steps"],1):
            assert v["step"]==step and 0<=v["correct"][n]<=BATCH
            assert math.isfinite(v["loss"][n]) and math.isfinite(v["gradient"][n])
            t["updates"].append(dict(**head,step=step,correct=v["correct"][n],
                               loss=v["loss"][n],gradient=v["gradient"][n]))
    return arms


def motion(d,r,view,x=None):
    assert 1<=r["ticks"]<=CAP
    ns=[r["write"],r["reply"],r["rest"]]
    assert abs(sum(ns)-1)<.0001 and all(0.<=z<=1. for z in ns)
    assert r["argmax"]==np.argmax(ns)
    assert r["choice"]==(r["argmax"] if max(ns)>=THRESHOLD else 2)
    assert all(r[k]==v for k,v in rating(d,view,r).items())
    if x is not None:
        assert len(x)==r["ticks"] and x.shape==(r["ticks"],3)
        assert sha256(x.tobytes()).hexdigest()==r["actions"]
        assert np.isfinite(x).all() and (np.linalg.norm(x[:,:2],axis=1)<=6.0001).all()
        assert np.all((x[:,2]>=0)&(x[:,2]<=1))
        assert int((x[:,2]>=.65).sum())==r["raw"]
        assert int((np.linalg.norm(x[:,:2],axis=1)>.1).sum())==r["travelling"]
        down=False
        presses=0
        for pressure in x[:,2]:
            z=float(pressure)
            if z>=.65 and not down:
                down=True
                presses+=1
            elif down and z<=.35:
                down=False
        assert presses==r["presses"] and int(down)==r["held"]


def group_stats(rows):
    return sum(all(v["success"] for v in rows[j:j+3]) for j in range(0,len(rows),3))


def scan(t,folder,cfg,head,view):
    rec=report.read(folder/(view+".json"))
    assert rec["setup"]==signature(cfg) and rec["view"]==view
    f=folder/(view+".npy")
    assert digest(report.DATA/f)==rec["actions"]
    tape=array(f)
    j=0
    rows=rec["rows"]
    for idx,(r,d) in enumerate(zip(rows,scene_subset(view),strict=True)):
        assert (d["group"],d["intent"])==(r["group"],r["intent"])
        assert r["hidden"]==int(idx%24==0)
        if r["hidden"] and r["ticks"]>=15:
            assert r["restored"]==10
        motion(d,r,view,tape[j:j+r["ticks"]])
        j+=r["ticks"]
        t["screens_"+head["contact"]+head["family"]+str(head["seed"])].append(dict(**head,view=view,**r))
    assert j==len(tape)
    count=Counter(q["intent"] for q in rows if q["success"])
    total=lambda name:sum(q[name] for q in rows)
    summary=dict(n=len(rows),seen=total("seen"),before=sum(r["argmax"]==r["intent"] for r in rows),
        choices=total("right"),intended_press=sum(r["press0"]==r["intent"] and r["intent"]!=2 for r in rows),
        write=count[0],reply=count[1],still=count[2],triples=group_stats(rows),right=total("success"),
        unsafe=total("bad_press"),wrong=total("wrong"),held=total("held"),hidden=total("hidden"),
        replay=sum(r["restored"]==10 for r in rows),ticks=j,seconds=rec["seconds"],trace=rec["actions"])
    t["panels"].append(dict(**head,view=view,**summary))
    return summary,rows


def paired(t,folder,cfg,head):
    completed=0
    out=[]
    cards=list(subjects())
    for d in visits():
        i,k=d["group"],d["intent"]
        title="part"+str(i)+"_"+str(k)
        p=folder/(title+".json")
        if not exists(p):
            continue
        doc=report.read(p)
        assert doc["setup"]==signature(cfg) and doc["group"]==i and doc["intent"]==k
        answers=folder/(title+".private")
        assert doc["control"]==digest(report.DATA/answers)
        raw=json.loads(payload(answers))
        assert len(raw)==(0 if k==2 else len(doc["rows"]))
        assert len(doc["rows"])==1+int(k==0 and doc["rows"][0]["clean"])
        for j,r in enumerate(doc["rows"]):
            stage=r["stage"]
            assert stage==(k if j==0 else 3)
            prefix=title+"_"+str(stage)
            text=""
            x=None
            if r["entered"]:
                note=report.read(folder/(prefix+".json"))
                assert digest(report.DATA/folder/(prefix+".json"))==r["receipt"]
                data=payload(folder/(prefix+".private"))
                text=data.decode("ascii")
                assert sha256(data).hexdigest()==r["message"]==note["text"]
                x=array(folder/(prefix+".npy"))
                assert sha256(x.tobytes()).hexdigest()==note["trace"]
                assert note["draws"]<=WORDS
                assert len(x)==r["ticks"]+r["used"]<=CAP+TICKS+32
                assert r["characters"]==len(text)
                assert all(r[a]==note[a] for a in ("submitted","dropped","clean","retries","used"))
                x=x[:r["ticks"]]
            motion(d if j==0 else {"intent":1},r,"natural",x)
            if stage!=2:
                assert sha256(raw[j].encode()).hexdigest()==r["control"]
                assert r["correct"]==grade(cards[i],stage,text,r["submitted"])
                if r["delivered"]:
                    assert r["clean"] and raw[j]==text
                assert r["complete"]==int(bool(r["success"] and r["correct"] and r["delivered"]))
            else:
                assert r["complete"]==r["success"]
            rec=dict(**head,index=i,**r)
            out.append(rec)
            t["visits"].append(rec)
        completed+=1
    if completed!=36:
        return
    for stage in range(4):
        rows=[r for r in out if r["stage"]==stage]
        t["turns"].append(dict(**head,stage=stage,requested=12,attempts=len(rows),
               **{k:sum(v[k] for v in rows) for k in
                 ("success","entered","delivered","direct","correct","complete","typed_wrong",
                  "bad_press","held","out_held","dropped","retries","used","ticks","characters")}))
    all_three=sum(sum(r["complete"] for r in out if r["index"]==i and r["stage"]<3)==3 for i in range(12))
    four=sum(sum(r["complete"] for r in out if r["index"]==i)==4 for i in range(12))
    quiet=sum(r["complete"] for r in out if r["stage"]==2)
    safe=not any(r["typed_wrong"] or r["bad_press"] or r["held"] or r["out_held"] for r in out)
    t["visits_decisions"].append(dict(**head,three=all_three,four=four,silent=quiet,safe=int(safe),
                                   passed=int(all_three>=10 and quiet==12 and safe)))


def decision(summary):
    normal=summary["natural"][0]
    mirrored=summary["mirror"][0]
    for a,b in zip(summary["natural"][1],summary["mirror"][1],strict=True):
        assert a["image"]!=b["image"] and a["choice"]==b["choice"]
    both=sum(a["success"] and b["success"] and a["actions"]!=b["actions"] and a["intent"]<2
                  for a,b in zip(summary["natural"][1],summary["mirror"][1],strict=True))
    safe=not any(d[0]["unsafe"]+d[0]["wrong"]+d[0]["held"] for d in summary.values())
    hit=lambda r:r["write"]>=90 and r["reply"]>=90 and r["still"]==96 and r["triples"]>=84
    denies=all(summary[k][0]["right"]==summary[k][0]["n"] for k in ("missing","double","withdraw"))
    return dict(primary=normal["triples"],rotated=mirrored["triples"],moved=both,safe=int(safe),
                abstained=int(denies),passed=int(hit(normal) and hit(mirrored) and safe and denies))


def emit():
    t=defaultdict(list)
    for family in FAMILIES:
        for i in (1,2,3):
            arms=examine(t,family,i)
            if not arms:
                continue
            finished={}
            for k in PORTIONS:
                folder=Path("v2doorway"+k+family+str(i))
                if not exists(folder/"settings.json"):
                    continue
                cfg=report.read(folder/"settings.json")
                assert cfg==settings(family,i,k,arms[k if k!="visit" else "live"])
                head=dict(family=family,seed=i,contact=k)
                if k=="visit":
                    paired(t,folder,cfg,head)
                    continue
                available={v:scan(t,folder,cfg,head,v) for v in PANEL if exists(folder/(v+".json"))}
                if len(available)!=len(PANEL):
                    continue
                finished[k]=decision(available)
                t["decisions"].append(dict(**head,**finished[k]))
            if len(finished)==2:
                delta=finished["live"]["primary"]-finished["input"]["primary"]
                t["benefit"].append(dict(family=family,seed=i,delta=delta,gain=int(delta>=10)))
    for k,rows in t.items():
        if rows:
            report.output("doorway_"+k+".csv",rows)
    print("DOORWAY",len(t["fits"]),"readouts",len(t["panels"]),"panels",len(t["visits_decisions"]),"visit trials")


if __name__=="__main__":
    emit()
