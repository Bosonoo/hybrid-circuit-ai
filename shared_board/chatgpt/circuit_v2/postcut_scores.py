"""POSTCUT. Verify both paths and the 16-bit correctness masks."""
from pathlib import Path
from collections import defaultdict
from hashlib import sha256
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import secondpost_scores as parent
from secondpost_cases import SIGN
import postcut_totals as counts


def study(t,i):
    root=Path(f"v2postcut{i}")
    if not (report.DATA/root/"replay.json").exists():return
    study=defaultdict(list)
    parent.study(study,i)
    references={z["arm"]:z for z in study["tests"]}
    assert len(references)==9 and all(r["verified"]for r in references.values())
    v,job=parent.get(root/"exam.json")
    r,done=parent.get(root/"replay.json")
    z=v["proof"]
    assert r["exam"]==job and r["verified"]==SIGN(z)and z["seed"]==i
    assert z["code"]==sha256(Path(__file__).with_name("postcut_run.py").read_bytes()).hexdigest()
    assert z["ready"]==study["settings"][0]["settings"]
    assert z["deck"]==study["settings"][0]["data"]and z["origin"]==study["settings"][0]["bank"]
    assert z["original"]==references["delayed"]["replay"]and z["examiner"]==references["examiner"]["replay"]
    assert z["switch"]==references["delayed"]["model"]
    assert len(z["answers"])==72 and len(z["masks"])==1728
    t["receipts"].append(dict(**{k:x for k,x in z.items()if k not in ("answers","masks")},
                choices=SIGN(z["answers"]),exam=job,replay=done,proof=r["verified"],seconds=v["seconds"],again=r["seconds"]))
    outputs={(r["j"],r["arm"]):r for r in study["words"]}
    for x,flags in zip(study["items"],z["masks"],strict=True):
        j=x["j"]
        for k,b in zip(counts.OUT,flags,strict=True):
            target=x[k+("_old"if x["role"]else"_new")]
            for a,m in (("delayed",0),("examiner",15)):
                assert ((b>>m)&1)==int(outputs[j,a][k]==target)
        head={k:x[k]for k in ("seed","panel","j","group","world","role","change","p","posts","asks")}
        t["items"].append(dict(**head,**dict(zip(counts.OUT,flags))))
    counts.summarize(t,i)


def emit():
    t=defaultdict(list)
    for i in (1,2,3):study(t,i)
    for k,v in t.items():
        for j in range(0,len(v),2000):report.output("postcut_%s_%02d.csv"%(k,j//2000+1),v[j:j+2000])
    print("POSTCUT",len(t["items"]),t["decision"])


if __name__=="__main__":emit()
