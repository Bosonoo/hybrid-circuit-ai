"""POSTSEAM. Require full replay checks without publishing any words."""
from pathlib import Path
from collections import defaultdict
from hashlib import sha256
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from postseam_totals import recount


def study(t,i):
    for group in ("repeat","further"):
        rel=Path("v2postseam"+str(i))/group
        if not (report.DATA/rel/"replay.json").exists():continue
        a,b=(report.read(rel/(k+".json")) for k in ("exam","replay"))
        proof=a["proof"]
        assert b["proof"]==proof and proof["seed"]==i and proof["panel"]==group
        assert proof["method"]==sha256(Path(__file__).with_name("postseam_run.py").read_bytes()).hexdigest()
        src=Path("v2pagekeep"+str(i))/"keep"/group
        e,f=(report.read(src/(k+".json")) for k in ("exam","replay"))
        assert e["proof"]==f["proof"] and e["proof"]["policy"]==proof["policy"]
        for p,k in (("source","exam"),("restored","replay")):
            assert proof[p]==report.FILES[(src/(k+".json")).as_posix()]
        header=dict(seed=i,panel=group)
        t["tests"].append(dict(**{k:v for k,v in proof.items()if k!="arms"},
                    exam=report.FILES[(rel/"exam.json").as_posix()],replay=report.FILES[(rel/"replay.json").as_posix()],
                    seconds=a["seconds"],again=b["seconds"]))
        assert len(proof["arms"])==4
        for j in range(4,8):
            entry=proof["arms"][str(j)]
            path=src/("case%02d.json"%j)
            parent=report.read(path)
            assert entry["j"]==j and entry["actual"]==int(j%2==0)
            assert entry["casefile"]==report.FILES[path.as_posix()]==e["proof"]["records"][path.stem]
            assert entry["archive"]==parent["seal"]and entry["snapshot"]==parent["record"]["snapshot"]
            t["history"].append(dict(**header,start=entry.get("start",""),
                            **{k:v for k,v in entry.items()if k not in ("start","responses")}))
            for row in entry["responses"]:t["answers"].append(dict(**header,j=j,**row))
    if any(z["seed"]==i for z in t["tests"]):recount(t,i)


def emit():
    t=defaultdict(list)
    for i in range(1,4):study(t,i)
    for k,v in t.items():
        if v:report.output("postseam_"+k+".csv",v)
    print("POSTSEAM",len(t["history"]),t["decision"])


if __name__=="__main__":emit()
