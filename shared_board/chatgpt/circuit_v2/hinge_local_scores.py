"""Local HINGE scan, settings, power and training receipts at a verified cutoff."""
from pathlib import Path
import math
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from hinge_load import digest,signature,sources,verify


def stats(rows):
    assert rows and all(q["celsius"]<82 and q["free_mib"]>0 for q in rows)
    assert all(a["since"]<=b["since"] for a,b in zip(rows,rows[1:]))
    return dict(samples=len(rows),peak_c=max(q["celsius"] for q in rows),
                minimum_free_mib=min(q["free_mib"] for q in rows),
                peak_sample_watts=max(q["watts"] for q in rows))


def fields(x):
    return dict(seconds=x["seconds"],wall=x["since"],peak_bytes=x["peak"],rate=x["rate"],
                start=x["from_step"],through=x["through"])


def calibration():
    checks=report.read("v2hingelocalr/gradients.json")
    assert checks["code"]==digest(Path(__file__).with_name("hinge_kernel.py"))
    assert checks["test"]==digest(Path(__file__).with_name("test_hinge_kernel.py"))
    gradients=checks["rows"]
    assert len(gradients)==12
    assert {(q["seed"],q["ticks"]) for q in gradients}=={(i,j) for i in (1,2,3) for j in (1,17,97,256)}
    assert all(max(abs(q[k]) for k in ("forward","decay","stimulus","initial"))==0 for q in gradients)
    reference=None
    comparable=None
    rows=[]
    train=[]
    for suffix in ("","r"):
        backend="native" if suffix else "serial"
        for part in ("first","replay"):
            folder=Path("v2hingelocal"+suffix)/part
            config=report.read(folder/"settings.json")
            assert config["code"]==sources() and config["backend"]==backend
            assert config["local"]==digest(Path(__file__).with_name("hinge_local"+suffix+".py"))
            if suffix:
                assert config["kernel"]==checks["code"]
            comparable_config={k:v for k,v in config.items() if k not in ("local","kernel","backend")}
            if comparable is None:
                comparable=comparable_config
            assert comparable_config==comparable
            evidence=report.read(folder/"proof.json")
            if reference is None:
                reference=evidence
            assert reference==evidence
            sequence=report.read(folder/"progress.jsonl",True)
            assert sequence[0]["config"]==signature(config)
            done=sequence[-1]
            assert done["kind"]=="finished" and done["through"]==110
            if part=="replay":
                restart,=[r for r in sequence if r["kind"]=="restart"]
                assert restart["exact"] and restart["signature"]==signature(reference)
                assert done["from_step"]==100
            else:
                assert done["from_step"]==0
            identifier=dict(backend=backend,stage=part)
            milestones=[q for q in sequence if q["kind"]=="train"]
            assert sum(q["n"] for q in milestones)==done["through"]-done["from_step"]
            for q in milestones:
                train.append(dict(**identifier,**report.subset(q,"step n loss grad max_grad seconds rate")))
            readings=stats([q for q in sequence if q["kind"]=="power"])
            rows.append(dict(**identifier,**fields(done),**readings,seed=config["seed"],
                family=config["family"],mode=config["mode"],count=config["count"],view=config["view"],
                torch=config["torch"],batch=config["batch"],length=config["length"],
                data=config["data"],origin=config["origin"],source=config["local"],kernel=checks["code"] if suffix else "",
                proof=signature(evidence),model_optimizer_state=evidence["model_optimizer_state"],
                decisions=evidence["decisions"],losses=signature(evidence["losses"]),compared=evidence["n"],
                exact=True,within_limits=done["peak"]<=6.5*2**30 and done["since"]<=720,
                timing_110=int(done["rate"]>=15000) if part=="first" else ""))
    return gradients,rows,train


def stage(folder):
    if not (report.DATA/folder/"verified.json").is_file():
        return
    cfg=report.read(folder/"settings.json")
    meta=report.read(folder/"verified.json")
    assert signature(cfg)==meta["runner"]
    for file,key in cfg["code"].items():
        assert digest(Path(__file__).with_name(file+".py"))==key
    name=cfg["view"]+cfg["arm"]+str(cfg["seed"])
    assert folder.parent.name=="v2hingehome"+name
    assert folder.name==cfg["phase"]+str(cfg["attempt"])
    fit=Path("v2hinge"+cfg["phase"]+name)
    events=report.read(fit/"progress.jsonl",True)
    end=events[-1]
    params=report.read(fit/"settings.json")
    evidence=report.read(fit/"proof.json")
    assert meta["config"]==signature(params) and meta["proof"]==signature(evidence)
    assert params["origin"]==cfg["origin"] and params["code"]==sources()
    assert end["kind"]=="finished" and end["through"]==meta["step"]
    assert end["sha256"]==meta["final"] and params["view"]==cfg["view"]
    ckpts={str(r["step"]):r["sha256"] for r in events if r["kind"]=="checkpoint"}
    assert meta["checkpoints"]==ckpts
    assert all(math.isfinite(q["loss"]) and math.isfinite(q["max_grad"]) for q in events if q["kind"]=="train")
    if cfg["phase"]=="fit":
        assert verify(params,events,evidence,cfg["origin"],cfg["arm"][:4],cfg["arm"][4:]+str(cfg["seed"]))==end
        assert report.read(Path("v2hingepre"+name)/"proof.json")==evidence
    else:
        assert end["through"]==110 and end["from_step"]==0
        if name=="plainbareballadlarge1":
            assert report.read("v2hingelocalr/first/proof.json")==evidence
    samples=report.read(folder/"samples.jsonl",True)
    assert len(samples)==meta["n"] and meta["samples"]==report.FILES[(folder/"samples.jsonl").as_posix()]
    assert samples[-1]["step"]==end["through"]
    status=stats(samples)
    return dict(**report.subset(cfg,"arm seed view phase attempt backend origin torch"),
                **fields(end),**status,total=meta["total"],pause_seconds=meta["cooling"],
                min_disk_mib=min(s["disk"] for s in samples),on_ac=all(s["ac"] for s in samples),
                config=meta["config"],proof=meta["proof"],final=meta["final"],power=meta["samples"],
                **{"sha_"+k:v for k,v in cfg["code"].items()},
                **{"u"+k:v for k,v in ckpts.items()})


def emit():
    if not (report.DATA/"v2hingelocalr/replay/proof.json").is_file():
        return
    grad,rows,train=calibration()
    report.output("hinge_local_gradients.csv",grad)
    report.output("hinge_local_comparison.csv",rows)
    report.output("hinge_local_training.csv",train)
    complete=[]
    stopped=[]
    for p in sorted(report.DATA.glob("v2hingehome*/*/settings.json")):
        src=p.parent.relative_to(report.DATA)
        if p.with_name("stopped.json").is_file():
            cfg=report.read(src/"settings.json")
            q=report.read(src/"stopped.json")
            stopped.append(dict(**report.subset(cfg,"arm seed view phase attempt backend origin torch"),
                            **report.subset(q,"kind step n seconds")))
        else:
            row=stage(src)
            if row:
                complete.append(row)
    if complete:
        report.output("hinge_home.csv",complete)
    if stopped:
        report.output("hinge_halts.csv",stopped)
    print("Local scan",len(grad),len(rows),"stages",len(complete),"halts",len(stopped))


if __name__=="__main__":
    emit()
