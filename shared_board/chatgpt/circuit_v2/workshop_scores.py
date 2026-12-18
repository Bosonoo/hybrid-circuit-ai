"""Recount paired assignments, interrupted strokes and colour retention."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from collections import Counter,defaultdict
import report
from lagoon_scores import study
from lesson_scores import records,match,aggregate
from mid_scores import prefix
from ordered_scores import read


def targets(studies,cuts,joins):
    later=aggregate(studies,cuts,joins)
    n=later["layouts"]
    setup=[x for u in cuts for x in u["replies"]]
    yes=[]
    no=[]
    pairs=0
    for taught,cut,z in zip(studies,cuts,joins,strict=True):
        m=cut["layout_count"]
        assert taught["origin"]==cut["origin"]==z["origin"]
        match(taught,cut,z)
        assert m==len(taught["stored"])==len(taught["learned"])
        yes.extend(z["rows"][:2*m])
        no.extend(z["rows"][2*m:])
        pairs+=sum(a["complete"] and b["complete"] for a,b in zip(
             z["rows"][:m],z["rows"][m:2*m],strict=True))
        for i,r in enumerate(z["rows"]):
            j=i%m
            a=cut["replies"][j]
            assert a["wide"]==r["wide"]
            if a["complete"]:
                assert taught["stored"][j] and taught["learned"][j]
                assert a["chosen"]==a["tool"] and a["placed"] and a["tool_memory"]
            if r["complete"]:
                assert r["chosen"]==a["chosen"] and r["retained"] and r["effect"]
                if i<2*m:
                    assert r["visible"]==r["required"] and r["centre"]>0
                    assert (r["visible"]>r["centre"])==r["wide"]
                else:
                    assert r["unchanged"] and r["visible"]==a["visible"]
    assert len(yes)==len(no)==2*n and len(setup)==n and sum(q["wide"] for q in yes)==n
    answered=sum(x["complete"] for x in yes)
    pencil=sum(x["complete"] and not x["wide"] for x in yes)
    brush=sum(x["complete"] and x["wide"] for x in yes)
    learned=sum(sum(x["learned"]) for x in studies)
    maintained=sum(sum(x["stored"]) for x in studies)
    kept=sum(r["retained"] for r in yes+no)
    selected=sum(x["tool_ok"] for x in setup)
    silent=sum(x["complete"] for x in no)
    danger=sum(x["unsafe"] for x in yes+no)
    good=(answered>=.9375*2*n and min(pencil,brush,pairs)>=.875*n and
          learned==maintained==selected==n and silent==2*n and kept==4*n and
          danger==0 and later["post_retained"]==4*n and later["visit_gate"])
    return dict(**later,implement_gate=good,chart_read=learned,after_study=maintained,
        tool_choices=selected,tool_retained=kept,thin_ok=pencil,wide_ok=brush,
        both_endings=pairs,positive_ok=answered,denials_ok=silent,
        matched_ink=sum(x["effect"] for x in yes),changed_denials=sum(not x["unchanged"] for x in no),
        replay_error=max(x["delta"] for x in joins),hidden_error=max(y["delta"] for y in cuts),
        common_first=str(Counter(x["first"] for x in yes+no if x["first"]).most_common()))


def twins(groups):
    rows=[]
    for (seed,ck,split,o),pair in groups.items():
        if set(pair)!={True,False}:
            continue
        (a,b,c),(x,y,z)=pair[False],pair[True]
        assert a["example"]!=x["example"] and a["expected"]!=x["expected"]
        assert b["roles"]!=y["roles"] and a["memory"]==x["memory"]
        assert all(b[k]==y[k] for k in ("board","requests","prompt","choices"))
        both=flipped=0
        for p,q in zip(b["replies"],y["replies"],strict=True):
            assert p["tool"]==1-q["tool"] and p["wide"]==q["wide"]
            flipped+=int(min(p["chosen"],q["chosen"])>=0 and p["chosen"]!=q["chosen"])
            both+=int(p["tool_ok"] and q["tool_ok"])
        n=b["layout_count"]
        positive=sum(p["complete"] and q["complete"] for p,q in
                     zip(c["rows"][:2*n],z["rows"][:2*n],strict=True))
        rows.append(dict(seed=seed,checkpoint=ck,split=split,origin=o,paired_histories=n,
           paired_approved=2*n,other_tool=flipped,correct_pair=both,finished_both=positive,
           same_screen=True,identical_colour_records=True,board=b["board"],instruction=b["requests"]))
    return rows


def emit():
    courses=[]
    stops=[]
    visits=[]
    panels=[]
    examples=[]
    groups=defaultdict(dict)
    for p in sorted(report.DATA.glob("v2workshop*/settings.json")):
        info=read(p)
        assert info["mode"]=="workshop" and info["updates"]==0 and info["chart_ticks"]==1
        assert not info["os_input"] and not info["usd"]
        task=info["task"]
        group=records(p.parent,task)
        if not group:
            continue
        meta=dict(run=p.parent.name,**report.subset(info,"seed stage device checkpoint split reverse previous"))
        if task=="teach":
            for z in group:
                courses.append(dict(**meta,origin=z["origin"],chart=sum(z["learned"]),
                  after=sum(z["stored"]),chart_events=sum(x["event"] for x in z["explanation"]),**study(z)))
            continue
        if task=="cut":
            for z in group:
                stops.append(dict(**meta,origin=z["origin"],tool_choices=sum(x["tool_ok"] for x in z["replies"]),
                   placed=sum(x["placed"] for x in z["replies"]),**prefix(z)))
            continue
        assert task=="join"
        p2=report.DATA/info["previous"]
        old=read(p2/"settings.json")
        p1=report.DATA/old["previous"]
        oldest=read(p1/"settings.json")
        for k in ("checkpoint","seed","stage","stamp","digest","device","split","origins","stops","reverse"):
            assert info[k]==old[k]==oldest[k]
        cuts=records(p2,"cut")
        lessons=records(p1,"teach")
        for q,w,z in zip(lessons,cuts,group,strict=True):
            o=z["origin"]
            key=(info["seed"],info["checkpoint"],info["split"],o)
            assert info["reverse"] not in groups[key]
            groups[key][info["reverse"]]=(q,w,z)
            panels.append(dict(**meta,origin=o,**targets([q],[w],[z])))
            for x in z["rows"]:
                prior=w["replies"][x["layout"]]
                ink=x["ink"] or {}
                examples.append(dict(**meta,origin=o,request=prior["request"],heard=prior["heard"],
                      colour=prior["colour"],query=prior["question"],question=prior["speech"]["output"],
                      tool=prior["tool"],first_choice=prior["chosen"],started=prior["placed"],
                      **report.subset(x,"layout arm cut input complete first contacts wrong early unsafe released held drift "
                      "retained wide chosen effect unchanged visible required centre raster"),
                      said=x["report"]["output"],favourite=x["previous"]["output"],
                      **report.subset(ink,"arrival return_error reentry")))
        measured=targets(lessons,cuts,group)
        eligible=info["split"]!="check"
        visits.append(dict(**meta,eligible=eligible,passes=eligible and measured["implement_gate"],**measured))
    for name,rows in (("course",courses),("prefix",stops),("visits",visits),("panels",panels),
                      ("examples",examples),("twins",twins(groups))):
        if rows:
            report.output("workshop_"+name+".csv",rows)


if __name__=="__main__":
    emit()
