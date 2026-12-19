"""Verify offline copies of the authenticated worker surveys.

The provider is not contacted. Surveys list experiment histories and final
question packets in the dedicated working directory at each cutoff. No host,
endpoint, account, credentials, checkpoints or question text are exported.
"""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from report import DATA,output


def read(f):
    return json.loads(f.read_bytes())


def digest(x):
    return sha256(json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def check(f):
    role=re.fullmatch(r"v2papertrail([a-z]+?)(wide|long|base|endurance)",f.parent.name)
    assert role
    phase,arm=role.groups()
    lab=DATA/("v2workspace"+{"base":"verse","wide":"paper","long":"long","endurance":"endurance"}[arm])
    obj=read(f)
    at=obj["at"]
    assert re.fullmatch("[0-9 :-]+ UTC",at)
    seen=set()
    counts=Counter()
    receipt=[]
    for row in obj["rows"]:
        group=row["group"]
        if group in {"uncategorized","inflight"}:
            counts[group,"pending"]+=1
            continue
        assert group in {"history","checks","duty","witness","spell","request"}
        label=row["run"]
        assert re.fullmatch("[a-z0-9_]{1,92}",label) and (group,label) not in seen
        seen.add((group,label))
        stage=""
        if group=="history":
            tag=label
            stage=row["stage"]
            assert stage in {"start","held","train","plateau","checkpoint","finished","restart"}
        elif group=="checks" and label in {"control","gructrl","resctrl"}:
            group="fixture"
            tag=label
        elif group=="checks":
            tag=group+"_"+label
        else:
            tag=group+"_"+label.partition("_")[2]
        raw=lab/(tag+".json")
        value=read(raw) if raw.exists() else {}
        actual=value
        if group=="history":
            actual=dict(plan=value.get("plan"),progress=value.get("progress"))
        if digest(actual)==row["digest"]:
            status="exact"
        elif stage and stage!="finished" and value:
            old=dict(plan=value.get("plan"),progress=value.get("progress",[])[:row["n"]])
            status="exact prefix" if digest(old)==row["digest"] else "incomplete"
        elif stage and stage!="finished":
            status="in flight"
        else:
            status="unmatched"
        assert re.fullmatch(r"[a-f0-9]{64}",row["digest"])
        counts[group,status]+=1
        receipt.append(dict(survey=phase,arm=arm,utc=at,group=group,run=label,stage=stage,
                            step=row.get("step",""),lines=row.get("n",""),
                            status=status,digest=row["digest"]))
    assert sum(counts.values())==len(obj["rows"])
    return receipt,[dict(survey=phase,arm=arm,utc=at,group=k,state=q,n=n) for (k,q),n in sorted(counts.items())]


def partial():
    reports=[]
    fingerprints=set()
    for p in sorted(DATA.glob("v2workspace*/partial*.json")):
        assert re.fullmatch("[a-z0-9]+",p.stem)
        m=read(p)
        plan=m["plan"]
        rows=m["progress"]
        key=digest(dict(plan=plan,progress=rows))
        train=[q for q in rows if q["kind"]=="train"]
        reports.append(dict(record=p.stem,seed=plan["config"]["seed"],target=plan["config"]["target"],
                            first=rows[0]["step"],last=rows[-1]["step"],loss=train[-1]["loss"] if train else "",
                            repeated_record=key in fingerprints,history=key))
        fingerprints.add(key)
    return reports


def emit():
    panels=[]
    records=[]
    for f in sorted(DATA.glob("v2papertrail*/survey.json")):
        entries,groups=check(f)
        panels+=groups
        records+=entries
    if records:
        output("evidence_workers.csv",panels)
        for tag in sorted({r["survey"] for r in records}):
            output("evidence_runs_"+tag+".csv",[x for x in records if x["survey"]==tag])
    halted=partial()
    if halted:
        output("evidence_stopped.csv",halted)
    print("Compared",len(records),"entries,",Counter(r["status"] for r in records),
          len(halted),"preserved partial records")


if __name__=="__main__":
    emit()
