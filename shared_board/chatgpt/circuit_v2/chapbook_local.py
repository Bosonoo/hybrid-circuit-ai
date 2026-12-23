"""Check signatures and report local validation before authorising a timed GPU test."""
from pathlib import Path
import hashlib
import os
import sys
from statistics import median
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report


def check(seed,p):
    directory=Path("v2chapbook"+str(seed))/("sample_"+p)
    get=lambda stem:report.read(directory/(stem+".json"))
    a,b=get("pre"),get("fit")
    m=b["method"]
    assert m==a["method"]and m["arm"]==p and m["seed"]==seed and m["sample"]and m["device"]=="cpu"
    assert m["files"]=={k:hashlib.sha256((report.HERE/(k+".py")).read_bytes()).hexdigest()
                         for k in ("chapbook_cell","chapbook_train")}
    assert m["batch"]==2 and m["steps"]==3 and m["params"]==5071147
    assert a["updates"][1:]==b["updates"]and len(b["updates"])==2
    assert all(a[k]==b[k]for k in ("checkpoint","anchor","witness"))
    data=report.DATA/directory
    for key,file in (("checkpoint","saved.pt"),("trained","active.f32")):
        assert hashlib.sha256((data/file).read_bytes()).hexdigest()==b[key]
    go=a["updates"][0]
    assert go["grad"][4]>0 and go["grad"][5:]==[0.,0.]
    assert go["grad"][3]>0 and min(a["updates"][1]["grad"])>0
    return dict(arm=p,seed=seed,first=go["text"],last=b["updates"][-1]["text"],initial=m["original"],
           parent=m["parent"],parity=m["parity"],new=b["trained"],proof=b["witness"],
           step=median(a["times"]+b["times"]),elapsed=a["seconds"]+b["seconds"],
           parameters=m["params"],batch=m["batch"],pieces=768,extra=m["probe"],plan=m["fork_weight"],source=m["input"],
           start=report.FILES[(directory/"pre.json").as_posix()],
           repeat=report.FILES[(directory/"fit.json").as_posix()])


def emit():
    rows=[check(1,p)for p in ("plain","focus","contrast")]
    assert all(len({z[k]for z in rows})==1 for k in ("initial","parent","first"))
    assert len({z["new"]for z in rows})==3
    audit=report.read(Path("v2chapbook1/causal.json"))
    assert len(audit["paths"])==len(audit["supervision"])==3
    assert [z["plan"]for z in rows]==[0.,.25,.25]
    assert all(z["targets"]==8192 and all(t[0]==4096 for t in z["forks"])for z in audit["supervision"])
    for z in rows:
        y=audit["paths"][z["arm"]]
        assert y["serial"]<1e-5 and y["dims"]==546859
        assert bool(y["peak"])
        z.update(checks=y["checks"],initial_switch=y["program"],future=y["words"],serial=y["serial"],peak=y["peak"])
    report.output("chapbook_local.csv",rows)
    report.output("chapbook_teaching.csv",audit["supervision"])
    for z in rows:print(z["arm"],z["first"],z["last"],z["step"],z["elapsed"])


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    emit()
