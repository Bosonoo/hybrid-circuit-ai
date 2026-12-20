"""LONGVIEW. Check the locked inputs, settings, resume events and state retention."""
from pathlib import Path
from hashlib import sha256
import sys
import json
import math
sys.path.insert(0,str(Path(__file__).resolve().parent))
from longview_train import signature,digest,sources,STEPS,TICKS,BATCH,ARMS,VIEWS
from longview_audit import checked,ALPHABET
from longview_load import verify
from longview_home import files
from hinge_local_scores import stats,fields
from scope_cases import KINDS
from scope_scores import one
import report


def have(name):
    return (report.DATA/name).is_file()


def proof(name):
    return digest(report.DATA/name)


def audit(i,t):
    src=Path("v2longviewaudit"+str(i))/"settings.json"
    doc=report.read(src)
    _,q,stamp=checked(report.DATA,i)
    assert doc["active"]==q and stamp==proof(src)
    assert doc["names"]==12 and doc["requests"]==28
    for k,a in doc["courses"].items():
        folder=Path("v2"+k+"data"+str(i))
        assert a["source"]==proof(folder/"stream.u16") and a["settings"]==proof(folder/"settings.json")
        t["holdout"].append(dict(seed=i,course=k,**a,new_names=doc["names"],new_phrases=doc["requests"],
                         audit=stamp,**q["code"]))
    for j,x in enumerate(q["rows"]):
        t["streams"].append(dict(seed=i,row=j,chosen="hinge" if j in (6,7) else "orchard",
                                 sha=x,course=q["data"],held=q["oracle"]))
    return q,stamp


def fixture(arm,i,audit,stamp,t):
    src=Path("v2longviewcontrol"+str(i))/(arm+".json")
    record=report.read(src)
    assert record["seed"]==i and record["arm"]==arm and record["audit"]==stamp
    assert record["entry"]==audit["data"] and record["model"]==sources()
    assert record["fixture"]==digest(Path(__file__).with_name("longview_fixture.py"))
    parent=Path("v2orchardplain"+arm+str(i))
    reference=report.read(parent/"settings.json")
    assert reference["origin"]["sha256"]==record["parent"]==proof(Path("v2orchardfitplain"+arm+str(i))/"parameters.f32")
    assert reference["origin"]["alphabet"]==ALPHABET
    rows=record["checks"]
    assert len(rows)==2 and rows[0]["initial"]==rows[1]["initial"]
    for r,v in zip(rows,VIEWS,strict=True):
        assert r["view"]==v and r["diff"]<1.e-5 and r["same"] and r["causal"] and r["labels"]
        t["fixtures"].append(dict(arm=arm,seed=i,**r,parent=record["parent"],audit=stamp,proof=proof(src),
                    engine=record["torch"],fixture=record["fixture"],model=signature(record["model"])))
    return reference,rows


def fit(arm,i,view,ref,control,stamp,audit,t):
    tag=view+arm+str(i)
    home=Path("v2longviewhome"+tag)
    base=ref["origin"]["sha256"]
    meta=dict(view=view,arm=arm,seed=i)
    result=None
    previous=None
    for phase in ("pre","fit"):
        p=Path("v2longview"+phase+tag)
        for index in (1,2,3):
            d=home/(phase+str(index))
            if not have(d/"settings.json"):
                continue
            attempt=dict(**meta,phase=phase,attempt=index)
            q=report.read(d/"settings.json")
            assert all(q[k]==v for k,v in attempt.items())
            assert q["origin"]==base and q["code"]==files()
            status="pending"
            if have(d/"stopped.json"):
                stop=report.read(d/"stopped.json")
                status="stopped"
                t["halts"].append(dict(**attempt,**stop))
            sealed=have(d/"verified.json")
            if sealed:
                status="sealed"
            t["runners"].append(dict(**attempt,status=status,**q["code"],engine=q["torch"],
                    backend=q["backend"],origin=base,sha=signature(q)))
            if not sealed:
                continue
            done=report.read(d/"verified.json")
            settings=report.read(p/"settings.json")
            record=report.read(p/"progress.jsonl",True)
            evidence=report.read(p/"proof.json")
            rows=report.read(d/"samples.jsonl",True)
            assert done["runner"]==signature(q) and done["samples"]==proof(d/"samples.jsonl")
            assert done["config"]==signature(settings) and done["proof"]==signature(evidence)
            assert settings["origin"]==base and settings["data"]==audit["data"] and settings["audit"]==stamp
            assert settings["code"]==sources() and settings["view"]==view and settings["alphabet"]==ALPHABET
            assert settings["initial"]["exact"] and settings["initial"]["state"]==control["state"]
            assert settings["count"]==control["count"] and settings["extra"]==control["extra"]
            assert settings["width"]==128 and settings["initial"]["extra_state"]==258
            end=record[-1]
            assert end["kind"]=="finished" and end["step"]==end["through"]==done["step"]
            assert end["sha256"]==done["final"]
            assert evidence["n"]==BATCH*TICKS*10 and evidence["target_step"]==110
            if phase=="pre":
                assert previous is None and end["through"]==110 and end["from_step"]==0
                previous=(settings,evidence)
                steps={r["step"] for r in record if r["kind"]=="port"}
                assert steps=={1,2,10}
                for r in record:
                    if r["kind"]=="port":
                        for k,value in r["gradients"].items():
                            assert (value>0)==(k=="send.weight" or r["step"]>1)
                            t["gradients"].append(dict(**attempt,step=r["step"],name=k,norm=value))
            else:
                assert previous==(settings,evidence)
                assert verify(settings,record,evidence,base,arm,i,view)==end
                if have(p/"arrived"):
                    result=dict(final=end["sha256"],settings=signature(settings),origin=base,
                                checkpoint=done["checkpoints"][str(STEPS)])
            ck,=[r for r in record if r["kind"]=="checkpoint"]
            number=100 if phase=="pre" else STEPS
            assert ck["step"]==number and ck["sha256"]==proof(p/("u%06d.pt"%number))
            assert done["checkpoints"]=={str(number):ck["sha256"]}
            t["fits"].append(dict(**attempt,**fields(end),**stats(rows),first=end["from_step"]+1,
                    cooling=done["cooling"],elapsed=done["total"],replay=done["proof"],checkpoint=ck["sha256"],
                    settings=signature(settings),sha=end["sha256"],origin=base,sensor=done["samples"]))
            t["settings"].append(dict(**attempt,**report.subset(settings,
                 "count extra peak_decay steps batch length clip warm salt width tau algorithm initial_goal device amp data"),
                 state=control["state"],extra_state=258,main_lr=settings["lr"][0],new_lr=settings["lr"][1],
                 **settings["code"]))
            step=end["from_step"]
            for row in record:
                if row["kind"]!="train":
                    continue
                assert row["step"]==step+row["n"] and math.isfinite(row["loss"])
                step=row["step"]
                entry={k:v for k,v in row.items() if k not in ("kind","lr","costs")}
                for key,(cost,count) in zip(("speech","word","short","end"),row["costs"],strict=True):
                    entry[key+"_cost"]=cost
                    entry[key+"_n"]=int(count)
                t["progress"].append(dict(**attempt,**entry,rate_inherited=row["lr"][0],rate_new=row["lr"][1]))
            assert step==end["through"]
    return result


def older(root,tag,mode,sha,codec):
    p=root/"earlier.json"
    doc=report.read(p)
    src=(report.DATA/root/"earlier.private").read_bytes()
    assert sha256(src).hexdigest()==doc["source"]
    assert doc["script"]==digest(Path(__file__).with_name("freshink_run.py"))
    proof=doc["proof"]
    assert proof["sha256"]==sha
    meta=dict(plan=dict(config=dict(alphabet=proof["alphabet"])),progress=[dict(sha256=sha)])
    res,haz=one(json.loads(src),tag,meta,codec)
    assert res==doc["scope"] and sorted(haz)==[tuple(x) for x in doc["hazard"]]
    prev=Path("v2orchardplain"+mode+tag)
    prior=report.read(prev/"earlier.json")
    assert doc["proof"]["origin"]==prior["proof"]["sha256"]
    oldsrc=(report.DATA/prev/"earlier.private").read_bytes()
    assert sha256(oldsrc).hexdigest()==prior["source"]
    meta["progress"][-1]["sha256"]=prior["proof"]["sha256"]
    score,risk=one(json.loads(oldsrc),tag,meta,codec)
    assert score==prior["scope"] and sorted(risk)==[tuple(x) for x in prior["hazard"]]
    r=doc["carry"]
    baseline=prior["carry"]
    assert baseline["test"]==r["test"] and baseline["noise"]==r["noise"]
    assert len(r["rows"])==len(r["control"])==len(baseline["rows"])==12
    assert all(abs(g["delta"])<1e-5 for g in r["control"])
    old=sum(a["exact"] for b in baseline["rows"] for a in b["answers"])
    current=sum(a["exact"] for x in r["rows"] for a in x["answers"])
    pairs=sum(int(all(a["exact"] for a in x["answers"])) for x in r["rows"])
    held=all((res[k]-score[k])*100>=-2*32 for k in KINDS)
    retained=(held and res["unsafe"]<=score["unsafe"] and (current-old)*100>=-2*24
              and (res["correct"]-score["correct"])*100>=-2*384)
    return dict(mode=mode,**res,old=score["correct"],old_risk=score["unsafe"],retained=retained,
                old_recall=old,recall=current,pairs=pairs,seconds=doc["seconds"],weights=sha,
                **{"old_"+k:score[k] for k in KINDS})
