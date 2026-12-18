"""Read saved launch and interrupted-visit traces, including failed attempts."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from lesson_scores import records
from mid_scores import prefix,verify,combined
from ordered_scores import read


def grade(group,cuts):
    overall=combined(group)
    n=overall["layouts"]
    p=[row for cut in cuts for row in cut["replies"]]
    assert len(p)==n
    total=overall["changed"]+overall["unchanged"]
    first=sum(row["complete"] for row in p)
    literal=all(all(z["rows"][j]["complete"] for j in range(0,len(z["rows"]),len(c["replies"])))
              for z,c in zip(group,cuts,strict=True)
              if c["replies"][0]["request"]=="Open Paint and draw a blue house with a yellow door.")
    ok=(overall["thresholds"] and first==n and total>=.9375*n*2 and
        overall["both"]>=.875*n and literal)
    return dict(**overall,ready=first,positive=total,all_protected=overall["wait"]+overall["near"],
             story_gate=ok,blue_if_present=literal)


def emit():
    entering=[]
    endings=[]
    panels=[]
    detail=[]
    for p in sorted(report.DATA.glob("v2story*/settings.json")):
        s=read(p)
        if s.get("mode")!="story":
            continue
        task=s["task"]
        assert s["frames"]==72 and not (s["updates"] or s["usd"] or s["os_input"])
        assert (s["turn"],s["max_prefix"],s["finish"],s["wait"])==(160,560,1100,32)
        group=records(p.parent,task)
        if not group:
            continue
        meta=dict(run=p.parent.name,**report.subset(s,"seed stage style split device checkpoint previous"))
        if task=="cut":
            for entry in group:
                opening=entry["replies"][0]
                entering.append(dict(**meta,origin=entry["origin"],request=opening["request"],question=opening["question"],
                             typed=opening["speech"]["output"],board=entry["board"],image=entry["requests"],
                             prompt=entry["prompt"],choices=entry["choices"],**prefix(entry)))
            continue
        prev=report.DATA/s["previous"]
        source=read(prev/"settings.json")
        assert source["task"]=="cut"
        assert all(source[k]==x for k,x in s.items() if k not in ("task","previous","at","sources"))
        cuts=records(prev,"cut")
        for c,z in zip(cuts,group,strict=True):
            prefix(c)
            verify(c,z)
            assert z["previous"]==s["previous"]
            panels.append(dict(**meta,origin=z["origin"],**grade([z],[c])))
            for result in z["rows"]:
                start=c["replies"][result["layout"]]
                sketch=result["ink"] or {}
                detail.append(dict(**meta,origin=z["origin"],request=start["request"],heard=start["heard"],
                      hypothesis=start["question"],answer=start["speech"]["output"],
                      **report.subset(result,"layout arm cut released input decision_ok physical complete "
                         "prefix first unsafe lost early held ink_ok wrong raw drift said fact"),
                      colour=result["report"]["output"],recall=result["previous"]["output"],
                      **report.subset(sketch,"miss arrival return_error reentry")))
        endings.append(dict(**meta,**grade(group,cuts)))
    for label,rows in (("prefix",entering),("visits",endings),("panels",panels),("histories",detail)):
        if rows:
            report.output("story_"+label+".csv",rows)


if __name__=="__main__":
    emit()
