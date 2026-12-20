"""Checked input metadata, calibration and fitting receipts. No weights published."""
from pathlib import Path
import json
import math
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from hinge_cases import lock as mark
from scope_cases import KINDS
from scope_scores import one
from hashlib import sha256
from hinge_load import FAMILIES,MODES,verify,signature,digest,sources,STEPS


def check_fit(tag,mode,phase,folder,material,parent):
    cfg=report.read(folder/"settings.json")
    events=report.read(folder/"progress.jsonl",True)
    evidence=report.read(folder/"proof.json")
    view=cfg["view"]
    assert view in ("plain","rival") and cfg["penalty"]==.125 and cfg["gap"]==2. and cfg["row"]==6
    original=report.read(Path("v2spindle"+phase+mode+tag)/"settings.json")
    omitted=("code","package","data","steps","origin","condition","torch")
    assert {k:v for k,v in cfg.items() if k not in (*omitted,"view","penalty","gap","extra","row","foil")}=={k:v for k,v in original.items() if k not in omitted}
    assert cfg["foil"]==material["rival"] and cfg["extra"]==material["first"]
    assert original["data"]==material["previous"]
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
    assert cfg["package"]==digest(report.DATA/("v2hingedata"+tag[-1])/"settings.json")
    if phase=="pre":
        assert end["kind"]=="finished" and end["through"]==110 and sum(d["n"] for d in upd)==110
        if mode!="bare":
            assert cfg["initial"]["exact_parameters"]
            grad,=[d["gradients"] for d in events if d["kind"]=="port"]
            assert all(math.isfinite(v) and v>0 for v in grad.values())
    else:
        assert verify(cfg,events,evidence,parent,mode,tag)==end
        prior=Path("v2hingepre"+view+mode+tag)
        assert report.read(prior/"proof.json")==evidence and report.read(prior/"settings.json")==cfg
    base={k:v for k,v in cfg.items() if k not in ("code","initial","family","mode","seed")}
    record=dict(**meta,**base,**cfg["initial"],proof=signature(evidence),resume=phase=="fit",
                settings=signature(cfg),final=end["sha256"],from_step=end["from_step"],through=end["through"],
                seconds=end["seconds"],tokens_sec=end["rate"],wall=end["since"],peak=end["peak"],
                **{"code_"+k:v for k,v in cfg["code"].items()})
    return record,upd


def training(arm,seed,view,tables):
    tag=arm[4:]+str(seed)
    mode=arm[:4]
    data=report.read(Path("v2hingedata"+str(seed))/"settings.json")
    prior=report.read(Path("v2spindlefit"+mode+tag)/"progress.jsonl",True)[-1]
    assert prior["kind"]=="finished"
    finished=None
    for phase in ("pre","fit"):
        local=Path("v2hinge"+phase+view+mode+tag)
        if not (report.DATA/local/"proof.json").exists():
            continue
        if not (report.DATA/local/"progress.jsonl").exists():
            continue
        events=[json.loads(x) for x in (report.DATA/local/"progress.jsonl").read_bytes().splitlines()]
        if events[-1]["kind"]!="finished":
            continue
        record,log=check_fit(tag,mode,phase,local,data,prior["sha256"])
        assert record["view"]==view
        tables["fits"].append(record)
        tables["training_"+str(seed)].extend(dict(view=view,**r) for r in log)
        if phase=="fit" and (report.DATA/local/"arrived").is_file():
            assert digest(report.DATA/local/"parameters.f32")==record["final"]
            finished=record
    return finished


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
    prev=Path("v2spindleafter"+mode+tag)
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
