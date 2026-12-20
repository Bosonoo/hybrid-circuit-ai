"""Checked input metadata, calibration and fitting receipts. No weights published."""
from pathlib import Path
import json
import math
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from spindle_cases import lock as mark
from freshink_fits import older
from orchard_load import FAMILIES,MODES,verify,signature,digest,sources,STEPS


def check_fit(tag,mode,phase,folder,material,parent):
    cfg=report.read(folder/"settings.json")
    events=report.read(folder/"progress.jsonl",True)
    evidence=report.read(folder/"proof.json")
    view=cfg["view"]
    assert view in ("plain","rival") and cfg["penalty"]==.5 and cfg["gap"]==2. and cfg["row"]==3
    original=report.read(Path("v2spindle"+phase+mode+tag)/"settings.json")
    omitted=("code","package","data")
    assert {k:v for k,v in cfg.items() if k not in (*omitted,"view","penalty","gap","extra","row","foil")}=={k:v for k,v in original.items() if k not in omitted}
    assert cfg["foil"]==material["rival"] and cfg["extra"]==material["reserve"]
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
    assert cfg["package"]==digest(report.DATA/("v2orcharddata"+tag[-1])/"settings.json")
    if phase=="pre":
        assert end["kind"]=="finished" and end["through"]==110 and sum(d["n"] for d in upd)==110
        if mode!="bare":
            assert cfg["initial"]["exact_parameters"]
            grad,=[d["gradients"] for d in events if d["kind"]=="port"]
            assert all(math.isfinite(v) and v>0 for v in grad.values())
    else:
        assert verify(cfg,events,evidence,parent,mode,tag)==end
        prior=Path("v2orchardpre"+view+mode+tag)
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
    data=report.read(Path("v2orcharddata"+str(seed))/"settings.json")
    prior=report.read(Path("v2refrainfit"+mode+tag)/"progress.jsonl",True)[-1]
    assert prior["kind"]=="finished"
    finished=None
    for phase in ("pre","fit"):
        local=Path("v2orchard"+phase+view+mode+tag)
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
