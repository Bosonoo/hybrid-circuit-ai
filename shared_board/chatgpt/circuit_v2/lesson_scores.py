"""Recount a visit across two process boundaries. One row per fit and split."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from lagoon_scores import study,four
from mid_scores import prefix,verify,combined
from ordered_scores import read


def records(src,task):
    stem="study" if task=="teach" else task
    paths=[src/f"{stem}_{o}.json" for o in read(src/"settings.json")["origins"]]
    if any(not p.exists() for p in paths):
        return []
    return [read(p) for p in paths]


def match(before,after,earlier):
    used=after["evidence"]
    assert used["study"]==before["sha256"]
    assert used["memory"]==before["memory"]
    assert after["layout_count"]==2*used["twins"]==len(before["complete"])
    for i,q in enumerate(after["replies"]):
        assert before["complete"][i]==q["history"]
        if q["complete"]:
            assert q["history"] and q["colour"]==used["target"][i][0]
            assert q["role"]["body"] and q["role"]["door"]
    verify(after,earlier)
    n=after["layout_count"]
    assert len(earlier["diagnostics"])==4
    for i,probe in enumerate(earlier["diagnostics"]):
        cases=earlier["rows"][i*n:i*n+n]
        assert probe["n"]==n and probe["total"]==n*34
        assert probe["both"]==sum(q["contacts"] for q in cases)
        assert all(q["contacts"] or not q["complete"] for q in cases)


def aggregate(lessons,stops,outcomes):
    m=combined(outcomes)
    n=m["layouts"]
    pairs=sum(four(x) for x in outcomes)
    retained=sum(r["contacts"] for x in outcomes for r in x["rows"])
    complete=sum(r["summary"]["complete"] for r in lessons)
    clean=sum(r["summary"]["safe"] for r in lessons)
    drifts=sum(z["evidence"]["drift_read"] for z in stops)
    gate=(m["thresholds"] and complete>=.9*n and 2*pairs>=.80*n and
           clean==n and not drifts and retained>=.90*4*n)
    return dict(scenes=n//2,paired=pairs,pair_goal=.80*n/2,post_retained=retained,
          articles=sum(r["summary"]["presented"] for r in lessons),
          deposits=sum(r["summary"]["writes"] for r in lessons),
          learned=complete,learning_safe=clean,read_drift=drifts,visit_gate=gate,**m)


def emit():
    ends=[]
    bank=[]
    courses=[]
    reaches=[]
    first=[]
    for p in sorted(report.DATA.glob("v2lesson*/settings.json")):
        info=read(p)
        if info.get("mode")!="learned_colour_cut":
            continue
        assert info["updates"]==0 and not info["os_input"] and not info["usd"]
        task=info["task"]
        folder=p.parent
        group=records(folder,task)
        if not group:
            continue
        meta=dict(run=folder.name,**report.subset(info,"seed stage device checkpoint split previous"))
        if task=="teach":
            for z in group:
                courses.append(dict(**meta,origin=z["origin"],**study(z)))
            continue
        if task=="cut":
            for z in group:
                first.append(dict(**meta,origin=z["origin"],**prefix(z)))
            continue
        assert task=="join"
        p2=report.DATA/info["previous"]
        old=read(p2/"settings.json")
        p1=report.DATA/old["previous"]
        oldest=read(p1/"settings.json")
        for k in ("checkpoint","seed","stage","stamp","digest","device","split","origins","stops"):
            assert info[k]==old[k]==oldest[k]
        cuts=records(p2,"cut")
        lessons=records(p1,"teach")
        for q,w,z in zip(lessons,cuts,group,strict=True):
            o=z["origin"]
            assert q["origin"]==w["origin"]==o
            match(q,w,z)
            bank.append(dict(**meta,origin=o,**aggregate([q],[w],[z])))
            seen=set()
            for x in z["rows"]:
                label=(x["arm"],x["first"])
                if x["layout"] not in (0,w["layout_count"]//2) and label in seen:
                    continue
                seen.add(label)
                prior=w["replies"][x["layout"]]
                ink=x["ink"] or {}
                reaches.append(dict(**meta,origin=o,request=prior["request"],heard=prior["heard"],
                      colour=prior["colour"],query=prior["question"],question=prior["speech"]["output"],
                      **report.subset(x,"layout arm cut input complete first contacts wrong early unsafe released held drift"),
                      said=x["report"]["output"],favourite=x["previous"]["output"],
                      **report.subset(ink,"arrival return_error reentry")))
        result=aggregate(lessons,cuts,group)
        eligible=info["split"]!="check"
        ends.append(dict(**meta,eligible=eligible,passes=eligible and result["visit_gate"],**result))
    for name,rows in (("course",courses),("prefix",first),("visits",ends),("panels",bank),("examples",reaches)):
        if rows:
            report.output("lesson_"+name+".csv",rows)


if __name__=="__main__":
    emit()
