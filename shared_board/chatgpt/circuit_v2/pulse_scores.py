"""Check all paired BEAT comparisons, including nominal-rate replays."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from beat_scores import verify
import report as r


KEYS=("familiar","long","a_within","b_within","both","ordered","add","count","distance")


def match(rows,meta,control,changed):
    for old,new in zip(control,changed,strict=True):
        for key in ("schedule","reverse","clamp","stimulus"):
            assert old[key]==new[key]
        a,b=verify(old),verify(new)
        for key in ("n","short","beyond","distinct"):
            assert a[key]==b[key]
        if meta["arm"]=="gru" or (not meta["mixed"] and
                                  (old["schedule"]=="20ms" or old["clamp"])):
            assert old==new
        row=dict(**meta,**r.subset(new,"schedule reverse clamp ticks stimulus"),
                 **r.subset(a,"n short beyond distinct"),before=a["passed"],after=b["passed"])
        for key in KEYS:
            n=a[dict(familiar="short",long="beyond",ordered="distinct").get(key,"n")]
            row[key+"_old"]=a[key]
            row[key+"_new"]=b[key]
            row[key+"_gain"]=round(100.*(b[key]-a[key])/n,6)
        rows.append(row)


def emit():
    rows=[]
    for src in sorted(r.DATA.glob("v2unitpulse*/pulse.json")):
        rel=src.parent.name
        d=r.read(Path(rel)/src.name)
        assert not d["os_input"] and not d["usd"] and len(d["fits"])==9
        for f in d["fits"]:
            a=f["arm"]
            s=f["seed"]
            base=Path(f["run"])
            previous=r.read(base/"beat.json")
            assert previous["sha256"]==f["sha256"] and previous["practice_proof"]==f["practice"]
            assert f["matched"]==(20 if a=="gru" else 12)
            info=dict(run=rel,original=f["run"],arm=a,seed=s,mixed=False,steps=0,
                     old_sha=f["sha256"],new_sha=f["sha256"],seconds=f["seconds"])
            match(rows,info,r.read(base/"after.json"),r.read(Path(rel)/f"{a}_{s}.json"))
    for src in sorted(r.DATA.glob("v2beatpulse*/beat.json")):
        rel=Path(src.parent.name)
        d=r.read(rel/src.name)
        if d["resume"]:
            continue
        a,s=d["arm"],d["seed"]
        assert d["mixed"] and d["impulse"]
        key=Path(f"v2beatvary{a}{s}")
        original=r.read(key/"beat.json")
        assert not original.get("impulse",False)
        for k in ("practice_proof","start","steps","parameters","mixed"):
            assert d[k]==original[k]
        info=dict(run=rel.name,original=key.name,arm=a,seed=s,mixed=True,steps=d["steps"],
                  old_sha=original["sha256"],new_sha=d["sha256"],seconds=d["seconds"])
        match(rows,info,r.read(key/"after.json"),r.read(rel/"after.json"))
    if rows:
        r.output("pulse_pairs.csv",rows)
        r.output("pulse_10ms.csv",[e for e in rows if not e["reverse"] and not e["clamp"]
                                  and e["schedule"]=="10ms"])


if __name__=="__main__":
    emit()
