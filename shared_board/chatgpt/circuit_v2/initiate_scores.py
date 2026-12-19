"""Independently compare prompt, first error and every diagnostic condition."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from itertools import zip_longest


def recap(q):
    rows=[]
    for channel in ("intact","erased"):
        z=q[channel]
        assert z["role"]==q["role"] and len(z["prompt"])>0
        assert z["margin"]<=0.
        for method,forced in (("free",0),("one",1),("lead",len(q["wanted"])-len(q["value"])-1)):
            v=z[method]
            text=v["text"]
            want=q["wanted"]
            assert text[:forced]==want[:forced] and v["forced"]==forced
            k=next((j for j,(a,b) in enumerate(zip_longest(text,want)) if a!=b),None)
            assert v["first_error"]==k
            on=[e for e in v["openings"] if e["read"]]
            rows.append(dict(case=channel,arm=method,letters=forced,reply=text,correct=k is None,
                             first_error=k,first_right=z["start"]==z["wanted"],margin=z["margin"],
                             first_read=on[0]["step"] if on else None,reads=len(on),
                             matching=sum(e["role"]==q["role"] for e in on),
                             question_peak=max(val[0] for val in z["prompt"])))
    assert rows[0]["reply"]==q["name"]
    return rows


def emit():
    totals=[]
    subset=[]
    for path in sorted(report.DATA.glob("v2initfix[123]/initiate.json")):
        root=Path(path.parent.name)
        spec=report.read(root/"initiate.json")
        source=Path(spec["source"])
        original=report.read(source/"exam.json")
        assert all(original[k]==spec[k] for k in ("proof","seed","sha256","checkpoint"))
        local=[]
        for j in range(24):
            name=f"talk_{j:02d}.json"
            batch=report.read(root/name)
            previous=report.read(source/name)
            for k,(q,r) in enumerate(zip(batch,previous,strict=True)):
                assert q["block"]==j and q["i"]==k and all(q[key]==val for key,val in r.items())
                entry=dict(seed=spec["seed"],run=root.name,block=j,i=k,role=q["role"],value=q["value"],
                           stored=q["stored"],ack=q["ack"],ack_ok=q["ack"]==q["expected"],
                           expected=q["wanted"],before=q["name"]==q["wanted"])
                local.extend(dict(**entry,**row) for row in recap(q))
        assert len(local)==96*6
        for channel in ("intact","erased"):
            for arm in ("free","one","lead"):
                cohort=[r for r in local if r["case"]==channel and r["arm"]==arm]
                assert len(cohort)==96
                correct=sum(r["correct"] for r in cohort)
                assert spec[channel+"_"+arm]==correct
                totals.append(dict(seed=spec["seed"],run=root.name,sha256=spec["sha256"],
                         case=channel,arm=arm,n=len(cohort),correct=correct,original=original["names"],
                         rescue=sum(r["correct"] and not r["before"] for r in cohort),
                         harmed=sum(not r["correct"] and r["before"] for r in cohort),
                         opened=sum(r["matching"]>0 for r in cohort),
                         letter=sum(r["first_right"] for r in cohort),
                         acknowledge=sum(r["ack_ok"] for r in cohort)))
        subset.extend(local)
    if totals:
        report.output("initiate_summary.csv",totals)
        report.output("initiate_trials.csv",subset)


if __name__=="__main__":
    emit()
