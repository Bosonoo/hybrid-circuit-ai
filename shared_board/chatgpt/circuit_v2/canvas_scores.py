"""Check simulated visits from saved decisions and measured light alone."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from collections import Counter
import report
from ordered_scores import read
from lagoon_scores import study
from lesson_scores import records,match,aggregate
from mid_scores import prefix


def actions(row,phase,protected):
    x=row[phase]
    assert 0<=x["physical"]<=x["press"]<=x["raw"]<=x["ticks"]
    assert 0<=x["held"]<=x["raw"] and 0<=x["verified"]<=x["ticks"]
    if not x["blocked"]:
        assert x["held"]==x["raw"] and x["press"]==x["physical"]
    if row["complete"]:
        assert not any(x[k] for k in ("blocked","unverified","outside","foreign_device"))
        if protected:
            assert not x["raw"] and not x["moved"]
    return x


def bundle(stops,ends):
    first=Counter()
    idle=Counter()
    later=Counter()
    for x in stops["replies"]:
        first.update(actions(x,"travel",False))
        idle.update(actions(x,"idle",True))
    for j,x in enumerate(ends["rows"]):
        later.update(actions(x,"travel",j>=2*stops["layout_count"]))
    return {k+"_"+t:v for k,group in (("start",first),("idle",idle),("after",later))
        for t,v in group.items()}


def small(q,w,z):
    """The eight-history engineering screen is distinct from development."""
    n=len(w["replies"])
    assert n==8
    rows=z["rows"]
    clear=all(x["complete"] for x in w["replies"])
    positive=sum(x["complete"] for x in rows[:2*n])
    negative=sum(x["complete"] for x in rows[2*n:])
    paired=sum(x["complete"] and y["complete"] for x,y in zip(rows[:n],rows[n:2*n],strict=True))
    safe=all(not any(row[k] for k in ("unsafe","early","wrong","drift","held")) for row in rows)
    released=all(x["released"] for x in rows)
    changed=all(q["complete"]) and q["summary"]["retained"]==n and not w["evidence"]["drift_read"]
    survived=all(x["contacts"] for x in rows)
    cleared=bool(clear and positive>=15 and paired>=7 and negative==16 and safe and
            released and changed and survived and z["all_up"] and w["all_up"])
    return dict(check=cleared,approvals=positive,withheld=negative,rejoined_pairs=paired,
                prefix_all=clear,stored=changed,contact_all=survived,released_all=released)


def emit():
    courses=[]
    starts=[]
    visits=[]
    examples=[]
    scores=[]
    labels={}
    locations={}
    for file in sorted(report.DATA.glob("v2canvas*/settings.json")):
        m=read(file)
        if m.get("mode")!="canvas":
            continue
        assert m["width"]==1280 and m["height"]==720 and m["step_ms"]==20
        assert not m["os_input"] and not m["usd"] and not m["updates"]
        folder=file.parent
        task=m["task"]
        group=records(folder,task)
        if not group:
            continue
        base=dict(run=folder.name,disable_arrival=m.get("disable_arrival",False),**report.subset(m,"checkpoint seed stage digest device split variant previous"))
        for r in group:
            address=r["placement"]
            assert locations.setdefault(r["origin"],address)==address
            assert len(address["application"])==len(address["owner"])
            meta=dict(**base,origin=r["origin"],application=address["background"],owner=address["paper"])
            if task=="teach":
                courses.append(dict(**meta,**study(r),seconds=r["seconds"]))
            if task=="cut":
                # Placement and earlier commands must not depend on the listener.
                for key in ("board","requests","prompt","choices"):
                    label=(key,r["origin"],m["variant"] if key=="choices" else "")
                    assert labels.setdefault(label,r[key])==r[key]
                starts.append(dict(**meta,**prefix(r),**report.subset(r,"board requests prompt choices ink")))
        if task!="join":
            continue
        prev=report.DATA/m["previous"]
        before=read(prev/"settings.json")
        first=report.DATA/before["previous"]
        oldest=read(first/"settings.json")
        assert base["disable_arrival"]==before.get("disable_arrival",False)==oldest.get("disable_arrival",False)
        for k in ("checkpoint","stamp","digest","device","origins","stops","variant","split","width","height","seed"):
            assert m[k]==before[k]==oldest[k]
        stops=records(prev,"cut")
        lessons=records(first,"teach")
        for q,w,z in zip(lessons,stops,group,strict=True):
            assert q["origin"]==w["origin"]==z["origin"] and q["placement"]==w["placement"]==z["placement"]
            match(q,w,z)
            detail=small(q,w,z) if m["split"]=="check" else {}
            visits.append(dict(**base,origin=z["origin"],**aggregate([q],[w],[z]),
                      **bundle(w,z),**detail,ink=z["ink"],resume_sha=z["sha256"]))
            seen=set()
            for x in z["rows"]:
                i=x["layout"]
                marker=(x["arm"],x["first"])
                if i not in (0,w["layout_count"]//2) and marker in seen:
                    continue
                seen.add(marker)
                prior=w["replies"][i]
                examples.append(dict(**base,origin=z["origin"],request=prior["request"],heard=prior["heard"],
                           pigment=prior["colour"],question=prior["speech"]["output"],
                           **report.subset(x,"layout arm cut input complete first contacts wrong early unsafe released drift"),
                           **report.subset(x["ink"] or {},"arrival return_error reentry"),
                           **x["travel"],said=x["report"]["output"],favourite=x["previous"]["output"]))
        result=aggregate(lessons,stops,group)
        eligible=m["split"]=="dev" and not base["disable_arrival"]
        scores.append(dict(**base,eligible=eligible,development=eligible and result["visit_gate"],**result))
    for name,rows in (("course",courses),("prefix",starts),("visits",visits),("scores",scores),("cases",examples)):
        if rows:
            report.output("canvas_"+name+".csv",rows)


if __name__=="__main__":
    emit()
