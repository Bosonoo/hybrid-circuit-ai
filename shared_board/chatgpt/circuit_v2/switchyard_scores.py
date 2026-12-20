"""Verified choice and hand evidence. No model loading and no private screenshots."""
from pathlib import Path
from collections import defaultdict
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import switchyard_train as school
import caravanr_train as baseline
from switchyard_cases import sign,audit,case,VIEWS,NEW,OLD,BACKWARD,FORWARD
from switchyard_run import KEYS,DRIVES,METHODS,identity,mark
from caravan_scores import decide,summary,gate,motor,have,proof


def prior(family,i):
    path=Path("v2caravanrfit"+family+str(i))
    cfg=report.read(path/"settings.json")
    assert cfg==baseline.settings(family,i,cfg["origin"])
    doc=report.read(path/"freshserial.json")
    assert doc["sha"]==proof(path/"freshserial.f32") and doc["settings"]==school.signature(cfg)
    return dict(method="serial",origin=cfg["origin"],weights=doc["sha"],settings=doc["settings"]),doc["train"]


def fit(family,i,t):
    path=Path("v2switchyardfit"+family+str(i))
    if not have(path/"settings.json"):
        return
    if have(path/"initial101.json"):
        src=report.read(path/"initial101.json")
        assert proof(path/"initial101.json")=="5b7b814054f8b79b49f1d968b9aa0b08f908939b4172f4aea33d0f813c32692b"
        t["halt"].append(dict(family=family,seed=i,key="livelocal",step=101,status="asymmetric gradient log",
                           code=src["code"]["switchyard_train"],settings=school.signature(src)))
    before,old=prior(family,i)
    cfg=report.read(path/"settings.json")
    assert cfg==school.settings(family,i,before["origin"])
    assert cfg["cells"]==6 and cfg["count"]==15773
    t["settings"].append(dict(family=family,seed=i,settings=school.signature(cfg),initial=cfg["initial"],
           base=before["origin"]["language"]["language"]["sha256"],prior=before["weights"],
           **report.subset(cfg,"count steps epochs batch seed0 lr decay clip labels cells bias order lock engine"),
           **cfg["code"]))
    heads={}
    signals={}
    for k in KEYS:
        if not have(path/(k+".json")):
            continue
        record=report.read(path/(k+".json"))
        assert record["settings"]==school.signature(cfg) and record["sha"]==proof(path/(k+".f32"))
        assert record["study"]+record["method"]==k and record["restart"]==list(range(101,111))
        info=record["train"]
        assert all(info[f]==old[f] for f in ("units","course","maximum","checksum","examples"))
        x=info["signal"]
        assert x==signals.setdefault(record["study"],x)
        if record["study"]=="live":
            assert old["signal"]==x
        log=record["updates"]
        assert [d["step"] for d in log]==list(range(1,513))
        assert log[0]["link_grad"]>0 and log[0]["rate_grad"]>0
        meta=dict(family=family,seed=i,key=k)
        for r in log:
            assert np.isfinite([r[v] for v in ("grad","loss","rate_grad","link_grad")]).all()
            t["updates"].append(dict(**meta,**r))
        t["fits"].append(dict(**meta,weights=record["sha"],updates=len(log),first=log[0]["loss"],
            end=log[-1]["loss"],restart=len(record["restart"]),fit_time=record["seconds"],**info))
        heads[k]=record["sha"]
    if len(heads)==len(KEYS):
        return dict(origin=before["origin"],weights=heads,settings=school.signature(cfg)),before


def item(d,x,obs,field):
    q=decide(d,dict(read=obs["read"],choice=x[field]))
    if field=="choice" and "links" in x:
        matrix=np.array(x["links"]).reshape(3,3)
        assert (matrix>=0).all() and np.allclose(matrix.sum(1),1,atol=1.e-6)
        q.update({"m"+str(i)+str(j):matrix[i,j] for i in range(3) for j in range(3)})
        q["diag"]=float(np.trace(matrix)/3)
        q["flipped"]=float(np.trace(matrix[:,::-1])/3)
    return q


def pair_count(a,b):
    assert len(a)==len(b)==96
    return sum(l["exact"]*r["exact"] for l,r in zip(a[::2],b[::2]))


def choices(folder,cfg,meta,t):
    sets=defaultdict(dict)
    for v in VIEWS:
        file=folder/(v+".json")
        if not have(file):
            continue
        doc=report.read(file)
        assert doc["setting"]==cfg and doc["view"]==v and len(doc["rows"])==96
        present=case(v)
        t["observations"].append(dict(**meta,view=v,n=96,sha=proof(file),seconds=doc["seconds"]))
        ref=Path("v2caravanrserial"+meta["family"]+str(meta["seed"]))/v
        for j,(d,row) in enumerate(zip(present,doc["rows"],strict=True)):
            assert row["cases"]==sign(d) and set(row["outputs"])=={"prior",*KEYS}
            if v in OLD:
                older=report.read(ref/f"trial{j}.json")
                assert row["read"]==older["read"] and row["frame"]==older["frame"]
                assert row["outputs"]["prior"]==dict(choice=older["choice"],state=older["state"])
            for key,z in row["outputs"].items():
                info=dict(**meta,key=key,view=v,number=j,case=d["index"],form=d["index"]//2%8)
                t["receipts"].append(dict(**info,state=z["state"],frame=row["frame"],cases=row["cases"]))
                for field in ("choice","bypass") if key!="prior" else ("choice",):
                    a=item(d,z,row,field)
                    q=dict(**info,variant=field,**a)
                    sets[key,field].setdefault(v,[]).append(q)
                    t["items"].append(q)
    answers=defaultdict(dict)
    for (key,field),by_view in sets.items():
        for view,rows in by_view.items():
            row=summary(rows)
            info=dict(**meta,key=key,variant=field,view=view)
            if "diag" in rows[0]:
                for k in ("diag","flipped"):
                    row[k]=float(np.mean([r[k] for r in rows[::2]]))
            answers[key,field][view]=row
            t["panels"].append(dict(**info,**row,**gate(row)))
        if all(v in by_view for v in NEW):
            right=pair_count(by_view["front"],by_view["rear"])
            unique=sum(a["where"]*b["where"] for a,b in zip(by_view["front"][::2],by_view["rear"][::2]))
            answers[key,field]["joint"]=right
            t["twins"].append(dict(**meta,key=key,variant=field,both=right,lists=unique,pairs=48))
        if len(by_view)==len(VIEWS):
            for name in NEW:
                for j in range(8):
                    subset=[x for x in by_view[name] if x["form"]==j]
                    t["forms"].append(dict(**meta,key=key,variant=field,view=name,form=j,**summary(subset)))
    return sets,answers


def hand(folder,stamp,meta,key,sets,t):
    results={}
    for view in NEW:
        path=folder/key/view
        if not have(path/"complete.json"):
            continue
        end=report.read(path/"complete.json")
        assert end["setting"]==stamp and len(end["receipts"])==96
        rows=[]
        ref=report.read(folder/(view+".json"))["rows"]
        for j,(d,z,r) in enumerate(zip(case(view),sets[key,"choice"][view],ref,strict=True)):
            p=path/f"trial{j}.json"
            e=report.read(p)
            assert proof(p)==end["receipts"][j] and e["cases"]==sign(d)
            assert e["setting"]==stamp and e["model"]==key and e["view"]==view
            assert all(e[a]==r["outputs"][key][a] for a in ("choice","state"))
            assert e["frame"]==r["frame"] and e["read"]==r["read"]
            q=motor(e,d,p)
            ok=int(z["exact"] and q["paint2"] and q["protected"] and d["intent"])
            rows.append(dict(**z,**q,delivered=ok))
            t["drawing"].append(dict(**meta,key=key,view=view,number=j,choice=z["exact"],allowed=d["intent"],
                                   **q,delivered=ok,seconds=e["seconds"]))
        u=summary(rows)
        assert set(gate(u))=={"fresh_ok","choice_ok","drawing_ok"}
        results[view]=u
        t["pen"].append(dict(**meta,key=key,view=view,**u,**gate(u)))
    return results


def compare(live,control,cut):
    w=[live[k]["exact"]-control[k]["exact"] for k in BACKWARD]
    suppressed=[live[k]["exact"]-cut[k]["exact"] for k in BACKWARD]
    gap=min(live[k]["exact"]-control[k]["exact"] for k in FORWARD)
    wrong=max(live[k]["held_wrong"]-control[k]["held_wrong"] for k in VIEWS)
    effect=int(min(w)>=12 and gap>=-2 and wrong<=0)
    return dict(reverse=w[0],late=w[1],rear=w[2],bypass_reverse=suppressed[0],
           bypass_late=suppressed[1],bypass_rear=suppressed[2],min_forward=gap,most_added_waits=wrong,
           improvement=effect,used=int(min(suppressed)>=12),specific=int(effect and min(suppressed)>=12))


def judgement(data,pen):
    choice=int(data["joint"]>=40 and all(gate(data[k])["choice_ok"] for k in VIEWS))
    physical=int(all(gate(pen[k])["fresh_ok"] for k in NEW))
    return dict(choices=choice,opposite=data["joint"],movement=physical,passed=choice*physical)


def one(family,i,t,physical=True):
    origin=fit(family,i,t)
    folder=Path("v2switchyard"+family+str(i))
    if not origin or not have(folder/"settings.json"):
        return
    cfg=report.read(folder/"settings.json")
    assert cfg==identity(family,i,*origin,cfg["hand"])
    assert cfg["hand"]==report.read(Path("v2friezefit"+str(i))/"fit.json")["sha"]
    meta=dict(family=family,seed=i)
    stamp=proof(folder/"settings.json")
    sets,data=choices(folder,stamp,meta,t)
    if physical:
        for key in KEYS:
            if (key,"choice") not in sets:
                continue
            pen=hand(folder,stamp,meta,key,sets,t)
            u=data[key,"choice"]
            if len(pen)==2 and len(u)==8:
                t["decisions"].append(dict(**meta,key=key,**judgement(u,pen)))
    for drive in DRIVES:
        a,b,c=(data[drive+"across","choice"],data[drive+"local","choice"],data[drive+"across","bypass"])
        if min(map(len,(a,b,c)))==8:
            t["effects"].append(dict(**meta,drive=drive,**compare(a,b,c)))


def emit():
    assert sign(audit())==school.LOCK
    t=defaultdict(list)
    for i in (1,2,3):
        for f in school.FAMILIES:
            one(f,i,t)
    for k in ("fits","panels","effects","pen","decisions"):
        print("SWITCHYARD",k,len(t[k]))
    for k,rows in t.items():
        if not rows:
            continue
        if k in ("items","updates","receipts","drawing"):
            for j in range(0,len(rows),1250):
                report.output("switchyard_"+k+"_"+str(1+j//1250).zfill(2)+".csv",rows[j:j+1250])
        else:
            report.output("switchyard_"+k+".csv",rows)


if __name__=="__main__":
    emit()
