"""Checked input metadata, calibration and fitting receipts. No weights published."""
from hashlib import sha256
from pathlib import Path
import json
import math
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from spindle_cases import lock as mark
from scope_cases import KINDS
from spindle_load import FAMILIES,MODES,verify,signature,digest,sources,STEPS
from scope_scores import one


def check_fit(tag,mode,phase,folder,material,parent):
    cfg=report.read(folder/"settings.json")
    events=report.read(folder/"progress.jsonl",True)
    evidence=report.read(folder/"proof.json")
    assert cfg["data"]==material["sha256"] and cfg["code"]==sources()
    assert cfg["origin"]==parent and cfg["condition"]==mark() and cfg["mode"]==mode
    assert cfg["family"]==tag[:-1] and cfg["seed"]==int(tag[-1])
    assert events[0]["config"]==signature(cfg)
    assert all(math.isfinite(x) for x in evidence["losses"])
    assert all(a["step"]<=b["step"] for a,b in zip(events,events[1:]))
    end=events[-1]
    meta=dict(name=tag,mode=mode,phase=phase,seed=cfg["seed"])
    upd=[]
    for item in events:
        if item["kind"]=="train":
            detail={k:v for k,v in item.items() if k not in ("costs","lr","kind")}
            assert item["rate"]>0 and item["loss"]>=0
            for j,key in enumerate(("response","terms","short","end")):
                a,b=item["costs"][j]
                assert a>=0 and b>=0
                detail[key+"_loss"]=a
                detail[key+"_count"]=int(b)
            upd.append(dict(**meta,**detail,lr=item["lr"][0],new_rate=item["lr"][-1]))
    assert cfg["initial"]["exact_parameters"]
    assert cfg["package"]==digest(report.DATA/("v2spindledata"+tag[-1])/"settings.json")
    if phase=="pre":
        assert end["through"]==110 and sum(d["n"] for d in upd)==110
        if mode!="bare":
            assert cfg["initial"]["exact_parameters"]
            grad,=[d["gradients"] for d in events if d["kind"]=="port"]
            assert all(math.isfinite(v) and v>0 for v in grad.values())
    else:
        assert verify(cfg,events,evidence,parent,mode,tag)==end
        prior=Path("v2spindlepre"+mode+tag)
        assert report.read(prior/"proof.json")==evidence and report.read(prior/"settings.json")==cfg
    base={k:v for k,v in cfg.items() if k not in ("code","initial","family","mode","seed")}
    record=dict(**meta,**base,**cfg["initial"],proof=signature(evidence),resume=phase=="fit",
                settings=signature(cfg),final=end["sha256"],from_step=end["from_step"],through=end["through"],
                seconds=end["seconds"],tokens_sec=end["rate"],wall=end["since"],peak=end["peak"],
                **{"code_"+k:v for k,v in cfg["code"].items()})
    return record,upd


def older(root,tag,mode,sha,codec):
    p=root/"earlier.json"
    doc=report.read(p)
    src=(report.DATA/root/"earlier.private").read_bytes()
    assert sha256(src).hexdigest()==doc["source"]
    assert doc["script"]==digest(Path(__file__).with_name("spindle_old.py"))
    proof=doc["proof"]
    assert proof["sha256"]==sha
    meta=dict(plan=dict(config=dict(alphabet=proof["alphabet"])),progress=[dict(sha256=sha)])
    res,haz=one(json.loads(src),tag,meta,codec)
    assert res==doc["scope"] and sorted(haz)==[tuple(x) for x in doc["hazard"]]
    prev=Path("v2refrain"+mode+tag)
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


def emit(codec):
    history={}
    tables={k:[] for k in ("data","streams","lessons","initial","fits","earlier")}
    for seed in (1,2,3):
        sub=Path("v2spindledata"+str(seed))
        if not (report.DATA/sub/"settings.json").exists():
            continue
        pack=report.read(sub/"settings.json")
        assert pack["test"]==mark() and pack["overlap"]==0 and pack["seed"]==seed
        assert digest(report.DATA/sub/"stream.u16")==pack["sha256"]
        for k,v in pack["code"].items():
            assert v==digest(Path(__file__).with_name(k+".py"))
        entry={k:v for k,v in pack.items() if k not in ("code","parts","lines")}
        entry.update({"maker_"+k:v for k,v in pack["code"].items()})
        assert len(pack["parts"])==len(pack["lines"])==16
        tables["data"].append(entry)
        for j,part in enumerate(pack["parts"]):
            assert part["row"]==j and part["group"]==pack["lines"][j] and part["overlap"]==0
            tables["streams"].append(dict(seed=seed,**{k:part.get(k,"") for k in
                ("row","group","salt","questions","heads","overlap","sha256","part","original","start","skipped","source")}))
            for k,v in sorted(part.get("counts",{}).items()):
                tables["lessons"].append(dict(seed=seed,row=j,group=part["group"],kind=k,n=v))
        for family in FAMILIES:
            tag=family+str(seed)
            case=Path("v2spindlecontrol"+str(seed))/(family+".json")
            if not (report.DATA/case).exists():
                continue
            rows=report.read(case)
            assert rows["code"]==sources()
            assert rows["script"]==digest(Path(__file__).with_name("spindle_fixture.py"))
            choices=MODES if family=="balladlarge" else ("bare",)
            assert [x["mode"] for x in rows["rows"]]==list(choices)
            for row in rows["rows"]:
                mode=row["mode"]
                prior=report.read(Path("v2refrainfit"+mode+tag)/"progress.jsonl",True)[-1]["sha256"]
                assert row["initial_weights"]==prior and row["lessons"]==pack["sha256"]
                assert row["exact"] and row["training_updates"]==0 and row["before_clip"]>0
                tables["initial"].append(row)
                for phase in ("pre","fit"):
                    root=Path("v2spindle"+phase+mode+tag)
                    log=report.DATA/root/"progress.jsonl"
                    if not log.exists():
                        continue
                    tail=log.read_bytes().splitlines()
                    if not tail or json.loads(tail[-1])["kind"]!="finished":
                        continue
                    d,events=check_fit(tag,mode,phase,root,pack,prior)
                    tables["fits"].append(d)
                    tables.setdefault("updates_"+str(seed),[]).extend(events)
                    if phase!="fit":
                        continue
                    item=Path("v2spindleafter"+mode+tag)
                    if (report.DATA/item/"earlier.json").exists() and (report.DATA/("v2refrain"+mode+tag)/"earlier.json").exists():
                        history[tag,mode]=older(item,tag,mode,d["final"],codec)
    tables["earlier"]=list(history.values())
    for k,rows in tables.items():
        if rows:
            report.output("spindle_"+k+".csv",rows)
    return history
