"""Recount complete answers and protected-state changes, never from a progress log."""
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report


def verify(run):
    info=report.read(run/"six.json")
    config=report.read(run/"settings.json")
    assert all(config[k]==v for k,v in info.items() if k!="seconds")
    assert not (info["os_input"] or info["updates"] or info["usd"])
    assert info["histories"]==48 and info["origin"] in (20751089,20771093)
    cases=config["cases"]
    assert info["proof"]==hashlib.sha256(json.dumps(cases,sort_keys=True,ensure_ascii=True).encode()).hexdigest()
    arm=info["method"]
    stage="thread" if arm=="mean" else arm
    root=Path(info["checkpoint"]).parent
    cfg=report.read(root/(stage+".json"))
    assert cfg["seed"]==info["seed"] and cfg["verified"] and cfg["sha256"]==info["sha256"]
    assert info["parent"]==(info["sha256"] if arm=="dock" else cfg["source"])
    allnames=[s for c in cases for a in list(c["names"].values())+[c["new"]] for s in a]
    assert len(allnames)==len(set(allnames))==336 and all(len(x)==4 for x in allnames)
    if arm!="dock":
        course=report.read(root/"practice.json")
        assert course["sha256"]==cfg["teacher"] and not set(course["practice"])&set(allnames)
    roles=info["roles"]
    assert len(roles)==6 and [c["changed"] for c in cases]==roles
    rows=[]
    for j,c in enumerate(cases):
        assert c["block"]==j and c["order"].index(c["changed"])<=2
        sample=report.read(run/f"six_{j}.json")
        assert [r["role"] for r in sample["told"]]==c["order"]
        assert len(sample["rows"])==16
        for i,z in enumerate(sample["rows"]):
            index=i%8
            new=c["changed"]
            assert z["id"]==j*8+index and z["branch"]==("real" if i<8 else "imagine")
            assert z["changed"]==new and z["new"]==c["new"][index]
            assert z["old"]==c["names"][new][index]
            assert set(z["questions"])==set(roles)
            assert z["heard"].startswith("No, my " if i<8 else ("Imagine my " if i%2==0 else "Suppose my "))
            for role,m in z["questions"].items():
                name=z["new"] if role==new and i<8 else c["names"][role][index]
                assert m["name"]==name and m["wanted"]=="Your "+role+"'s name is "+name+"."
                assert m["prompt"]=="What is my "+role+("'s name?" if c["forms"][role] else " called?")
                assert (m["stored"] is None)==(arm=="dock")
                assert (m["drift"] is None)==(arm=="dock")
        rows.extend(sample["rows"])
    return info,rows


def correct(row):
    return row["wanted"]==row["said"]


def score(rows,roles,arm,base):
    actual=rows[0]["branch"]=="real"
    notes=[x for r in rows for x in r["questions"].values()]
    assert len(rows)==48 and len(notes)==288
    totals={k:sum(correct(r["questions"][k]) for r in rows) for k in roles}
    by_id={q["id"]:q for q in base}
    assert set(by_id)==set(range(48))
    losses=0
    for z in rows:
        orig=by_id[z["id"]]
        assert all(z[k]==orig[k] for k in ("id","changed","branch","old","new","heard","right_drawing"))
        losses+=int(orig["right_drawing"]==orig["drawing"] and z["right_drawing"]!=z["drawing"])
    all_6=sum(all(map(correct,z["questions"].values())) for z in rows)
    right=sum(totals.values())
    branch=sum(correct(z["questions"][z["changed"]]) for z in rows)
    extra={}
    if arm!="dock":
        def affected(z):
            return (any(z[k]["other" if actual else "all"]!=0 for k in ("mark1","mark2")) or
                    any(x["drift"]["all"]!=0 for x in z["questions"].values()))
        extra=dict(stored=sum(z["stored"]==z["name"]+"." for z in notes),
            changed_charge=sum(r["mark1"]["target"]!=0 for r in rows),
            interference=sum(affected(z) for z in rows),
            at_update=sum(r["mark1"]["other" if actual else "all"]!=0 for r in rows),
            after_cup=sum(r["mark2"]["other" if actual else "all"]!=0 for r in rows),
            on_question=sum(z["drift"]["all"]!=0 for z in notes))
    floor=min([all_6,branch]+list(totals.values()))>=44
    return dict(total=right,all_six=all_6,queried_change=branch,other=right-branch,**totals,
            drawing=sum(z["right_drawing"]==z["drawing"] for z in rows),
            cup=sum(z["right_location"]==z["location"] for z in rows),
            lost_drawing=losses,**extra,
            screen=floor and losses==0 and arm!="dock" and extra["interference"]==0)


def emit():
    table={}
    results=[]
    traces={}
    for p in sorted(report.DATA.glob("v2sixtest*/six.json")):
        name=Path(p.parent.name)
        info,rows=verify(name)
        seed,arm=info["seed"],info["method"]
        key=(info["parent"],info["proof"],arm)
        assert key not in table
        table[key]=(name,info,rows)
    for (parent,proof,arm),(name,info,rows) in table.items():
        if (parent,proof,"dock") not in table:
            continue
        _,match,ref=table[parent,proof,"dock"]
        seed=info["seed"]
        assert seed==match["seed"]
        header=dict(run=name.name,seed=seed,method=arm,origin=info["origin"])
        for b in ["real","imagine"]:
            subset=[z for z in rows if z["branch"]==b]
            base=[z for z in ref if z["branch"]==b]
            data=score(subset,info["roles"],arm,base)
            results.append(dict(**header,branch=b,**data,proof=proof,sha256=info["sha256"],
                   parent=parent,seconds=info["seconds"]))
            for z in subset:
                for role,t in z["questions"].items():
                    traces.setdefault(seed,[]).append(dict(**header,branch=b,id=z["id"],changed=z["changed"],
                         action=z["heard"],reply=z["response"],role=role,**t,exact=correct(t),
                         drawing=z["drawing"]==z["right_drawing"],location=z["location"]==z["right_location"]))
    if results:
        report.output("six_summary.csv",results)
    for seed,r in traces.items():
        for origin in sorted({z["origin"] for z in r}):
            suffix="_fresh" if origin==20771093 else ""
            report.output(f"six_examples_{seed}{suffix}.csv",[z for z in r if z["origin"]==origin])


if __name__=="__main__":
    emit()
