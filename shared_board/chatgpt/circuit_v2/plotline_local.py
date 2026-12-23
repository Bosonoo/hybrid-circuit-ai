"""Check signatures and report local validation before authorising a timed GPU test."""
from pathlib import Path
import hashlib
import os
import sys
from statistics import median
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report


def check(seed,p):
    directory=Path("v2plotline"+str(seed))/("sample_"+p)
    get=lambda stem:report.read(directory/(stem+".json"))
    a,b=get("pre"),get("fit")
    m=b["method"]
    assert m==a["method"]and m["arm"]==p and m["seed"]==seed and m["sample"]and m["device"]=="cpu"
    assert m["files"]=={k:hashlib.sha256((report.HERE/(k+".py")).read_bytes()).hexdigest()
                         for k in ("plotline_cell","plotline_train","plotline_contact")}
    assert m["batch"]==2 and m["steps"]==3 and m["params"]==5077291
    assert a["updates"][1:]==b["updates"]and len(b["updates"])==2
    assert all(a[k]==b[k]for k in ("checkpoint","anchor","witness"))
    data=report.DATA/directory
    for key,file in (("checkpoint","saved.pt"),("trained","active.f32")):
        assert hashlib.sha256((data/file).read_bytes()).hexdigest()==b[key]
    go=a["updates"][0]
    assert go["grad"][4]>0 and go["grad"][5:7]==[0.,0.] and go["grad"][7]>0
    assert go["grad"][3]>0 and min(a["updates"][1]["grad"])>0
    return dict(arm=p,seed=seed,first=go["text"],contact=go["grad"][7],short_state=m["contact"]["state"],field=m["contact"]["field"],sensed=m["contact"]["precision"],last=b["updates"][-1]["text"],initial=m["original"],
           parent=m["parent"],parity=m["parity"],new=b["trained"],proof=b["witness"],
           step=median(a["times"]+b["times"]),elapsed=a["seconds"]+b["seconds"],
           parameters=m["params"],batch=m["batch"],pieces=768,extra=m["probe"],plan=m["fork_weight"],source=m["input"],
           start=report.FILES[(directory/"pre.json").as_posix()],
           repeat=report.FILES[(directory/"fit.json").as_posix()])


def witness(verify):
    import json
    return hashlib.sha256(json.dumps(verify,sort_keys=True).encode()).hexdigest()


def emit():
    rows=[check(1,p)for p in ("linked","pooled","shuffled")]
    assert all(len({z[k]for z in rows})==1 for k in ("initial","parent","first"))
    assert len({z["new"]for z in rows})==3
    audit=report.read(Path("v2plotline1/causal.json"))
    assert len(audit["paths"])==len(audit["supervision"])==3
    assert [z["plan"]for z in rows]==[.25,.25,.25]
    assert all(z["targets"]==8192 and all(t[0]==4096 for t in z["forks"])for z in audit["supervision"])
    for z in rows:
        y=audit["paths"][z["arm"]]
        assert y["serial"]<1e-5 and y["dims"]==553003
        assert bool(y["peak"])
        z.update(checks=y["checks"],initial_switch=y["program"],future=y["words"],serial=y["serial"],peak=y["peak"])
    proof=[]
    for i in (1,2,3):
        home=Path(f"v2plotline{i}")
        if not (report.DATA/home/"causal.json").is_file():continue
        notice=report.read(home/"causal.json")
        result=report.read(home/"audit.json")
        for name in ("linked","pooled","shuffled"):
            z=check(i,name)
            source="linked" if name=="shuffled"else name
            record=result["controls"][source]
            assert z["field"]==record["hash"]==notice["trials"][name]["field"]
            assert z["short_state"]==1042 and record["params"]==9345
            proof.append(dict(**z,coefficient_count=record["params"],practice=record["schedule"],
                  full=record["full"],fit=record["fit"],replayed=record["replay"],trace=record["proof"],
                  **record["letters"],prior=notice["trials"][name]["fixed"],
                  direct=notice["trials"][name]["error"],version=witness(notice)))
    report.output("plotline_starts.csv",proof)
    report.output("plotline_local.csv",rows)
    report.output("plotline_teaching.csv",audit["supervision"])
    for z in rows:print(z["arm"],z["first"],z["last"],z["step"],z["elapsed"])


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    emit()
