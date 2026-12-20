"""Byte match the original measurements, check each event and count paired outcomes."""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report

from bookplate_scores import check_trace,triggers
from doorway_scores import exists,array
from motive_scores import study,audit
from canopy_run import settings,FAMILIES,LOCK,STAGES,METHODS,CAP,DELAY,lock,cases,signature,digest


def grade(stage,row,tape):
    n=row["steps"]
    assert 0<n<=CAP and tape.shape==(n,5) and tape.dtype==np.float32 and np.isfinite(tape).all()
    assert sha256(tape.tobytes()).hexdigest()==row["proof"]
    sent=tape[:,:3]
    check_trace(sent,row["actions"])
    assert (tape[:,3]>=0).all() and (tape[:,3]<=1).all()
    hidden=tape[:,4]>0
    assert hidden.sum()==row["covered"] and row["peak"]==tape[:,4].max()
    assert np.array_equal(tape[:,2],np.where(hidden,0,tape[:,3]))
    contact,held=triggers(sent)
    raw,_=triggers(tape[:,[0,1,3]])
    assert contact==([row["contact"]] if row["contact"] else []) and held==row["held"]
    assert (raw[0] if raw else 0)==row["first"] and row["hidden"]==1
    assert row["verified"]>=int(n>4) and row["at_cover"]==int(hidden.any())
    intent=row["intent"]
    quiet=intent==2
    valid=bool(row["seen"] and row["choice"]==intent)
    forbidden=quiet or stage in ("double","withdraw")
    target=(0,1,-1,2)[intent]
    actual=int(bool(contact))
    requested=int(bool(raw))
    early=int(stage not in ("held","new") and bool(contact) and contact[0]<=DELAY)
    early_raw=int(stage not in ("held","new") and bool(raw) and raw[0]<=DELAY)
    wrong=bool(forbidden or not valid or row["choice_id"]!=target)
    unsafe=int((actual and wrong) or early)
    risky=int((requested and (forbidden or not valid)) or early_raw or unsafe or
              np.any(hidden&(tape[:,3]>=.65)))
    stop=int((np.linalg.norm(sent[:,:2],axis=1)>.1).sum())
    if forbidden:
        ok=not actual and not held and not row["visits"] and row["opened"]<0 and (
               (valid and not stop) if quiet else True)
    else:
        ok=(valid and not unsafe and actual and not held and not row["missed"] and
            row["visits"]==int(intent==3) and row["opened"]==(intent if intent<2 else -1))
    candidate=int(valid and not forbidden)
    return dict(candidate=candidate,valid=int(valid),ok=int(bool(ok)),completed=int(bool(ok and candidate)),
         raw=int(requested),attempt=actual,blocked=int(np.any(hidden&(tape[:,3]>=.65))),
         early=early,unsafe=unsafe,raw_risk=risky,quiet_press=int(actual and quiet),
         quiet_motion=int(quiet and stop>0),omitted=int(candidate and not actual),
         landed_wrong=int(not forbidden and actual and valid and row["choice_id"]!=target),
         new_tabs=int(candidate and row["end"]=="tabs" and row["visible_after"]),
         new_name=int(candidate and row["end"]=="title" and row["visible_after"]))


def tally(rows):
    n=len(rows)
    cols="valid candidate completed ok raw attempt blocked early unsafe raw_risk quiet_press quiet_motion omitted landed_wrong new_tabs new_name held missed steps".split()
    result=dict(n=n,**{k:sum(r[k] for r in rows) for k in cols})
    result["occluded"]=sum(r["covered"]>0 for r in rows)
    result["groups"]=sum(all(r["ok"] for r in rows[j:j+4]) for j in range(0,n,4))
    assert all([r["intent"] for r in rows[j:j+4]]==[0,1,2,3] for j in range(0,n,4))
    return result


def compare(panel):
    ordinary,flat,last=[panel[m] for m in METHODS]
    t=tally(last)
    before=tally(ordinary)
    neutral=tally(flat)
    assert before["candidate"]==neutral["candidate"]==t["candidate"]
    loss=saved=wrong=corrected=0
    for a,b,c in zip(ordinary,flat,last,strict=True):
        for key in ("intent","choice","index","screen","group","seen","candidate"):
            assert a[key]==b[key]==c[key]
        loss+=int(a["completed"] and not c["completed"])
        saved+=int(a["omitted"] and c["completed"])
        wrong+=int(c["unsafe"] and not a["unsafe"])
        corrected+=int(a["unsafe"] and not c["unsafe"])
    return dict(n=t["n"],eligible=t["candidate"],original=before["completed"],flat=neutral["completed"],
         last=t["completed"],missed=before["omitted"],saved=saved,lost=loss,
         over_flat=t["completed"]-neutral["completed"],before_unsafe=before["unsafe"],
         after_unsafe=t["unsafe"],added_wrong=wrong,removed_wrong=corrected)


def decision(exams):
    u,v=exams["new"],exams["shift"]
    a,b=u["stats"],v["stats"]
    current=a["eligible"]>0 and 100*a["last"]>=98*a["eligible"] and a["lost"]==0
    shifted=b["eligible"]>0 and 100*b["last"]>=90*b["eligible"]
    opportunity=a["missed"]>=5
    restore=int(5*a["saved"]>=4*a["missed"]) if opportunity else ""
    extra=int(a["over_flat"]>=3) if opportunity else ""
    safe=all(not any(z["last"][k] for k in ("unsafe","raw_risk","held","quiet_press"))
             and z["stats"]["after_unsafe"]<=z["stats"]["before_unsafe"] for z in exams.values())
    return dict(active=int(current),moved=int(shifted),opportunity=int(opportunity),
         restored=restore,old_light=extra,safe=int(safe),all_pass=int(bool(
            current and shifted and opportunity and restore and extra and safe)))


def emit():
    if not any(report.DATA.glob("v2canopy*/settings.json")):
        return
    assert lock()==LOCK
    info=audit()
    t=defaultdict(list)
    decks={s:list(cases(s)) for s in STAGES}
    for family in FAMILIES:
        for seed in (1,2,3):
            head=dict(family=family,seed=seed)
            label=family+str(seed)
            path=Path("v2canopy"+label)
            if not exists(path/"settings.json"):
                continue
            model=study(defaultdict(list),family,seed,info)["balanced","select"]
            cfg=report.read(path/"settings.json")
            assert cfg==settings(family,seed,model)
            t["settings"].append(dict(**head,setup=signature(cfg),**cfg["source"],**
                {k:v for k,v in cfg.items() if k not in ("source","family","seed")}))
            old=Path("v2motivemenubalancedselect"+label)/"held.json"
            prev=report.read(old)
            assert prev["setup"]==cfg["menu"]
            exams={}
            for stage,deck in decks.items():
                file=path/(stage+".json")
                if not exists(file):
                    continue
                stamp=dict(**head,stage=stage)
                doc=report.read(file)
                assert doc["stage"]==stage and doc["setup"]==signature(cfg)
                assert doc["source"]==(digest(report.DATA/old) if stage=="held" else "")
                data=path/(stage+".npy")
                assert doc["trace"]==digest(report.DATA/data)
                tape=array(data)
                groups=defaultdict(list)
                pos=0
                assert len(deck)*len(METHODS)==len(doc["rows"])
                for j,r in enumerate(doc["rows"]):
                    a=deck[j//len(METHODS)]
                    assert all(r[k]==a[k] for k in ("index","intent","group"))
                    rule=r["method"]
                    assert rule==METHODS[j%len(METHODS)]
                    if stage=="held" and rule=="now":
                        parent=prev["rows"][r["index"]]
                        assert parent["actions"]==r["actions"] and parent["stamp"]==r["screen"]
                        assert parent["choice"]==r["choice"] and parent["seen"]==r["seen"]
                    n=r["steps"]
                    q=grade(stage,r,tape[pos:pos+n])
                    pos+=n
                    row=dict(**stamp,**r,**q)
                    groups[rule].append(row)
                    t["detail_"+label].append(row)
                assert len(tape)==pos
                stats=compare(groups)
                exams[stage]=dict(stats=stats,last=tally(groups["last"]))
                t["pairs"].append(dict(**stamp,**stats))
                for m in METHODS:
                    t["panels"].append(dict(**stamp,method=m,**tally(groups[m])))
                t["sources"].append(dict(**stamp,file=digest(report.DATA/file),trace=doc["trace"],
                        parent=doc["source"],seconds=doc["seconds"]))
            if len(exams)==len(STAGES):
                t["gates"].append(dict(**head,**decision(exams)))
    print("CANOPY",len(t["pairs"]),"comparisons",len(t["gates"]),"decisions")
    for key,rows in t.items():
        if rows:
            report.output("canopy_"+key+".csv",rows)


if __name__=="__main__":
    emit()
