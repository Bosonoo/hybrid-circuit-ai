"""Pair the complete physical visits, retaining failed and unasked questions."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from successors import PAIRED
import atlas_scores
import atlas_bounds


def paths(stage,seed,panel):
    name=f"v2atlas{stage}{seed}p{panel:02d}"
    origin=21810197+20011*panel
    return (Path(name+"cut")/f"cut_{origin}.json",Path(name+"join")/f"join_{origin}.json")


def items(stage,seed,panel):
    pre,post=paths(stage,seed,panel)
    stats,rows,proof=atlas_scores.collect(report.DATA/post)
    assert stats["seed"]==seed and stats["stage"]==stage and stats["panel"]==panel
    x=report.read(pre)
    y=report.read(post)
    assert x["delta"]==y["hidden"]==y["delta"]==0. and y["all_up"] and y["discrete"]
    return stats,rows,proof,x,y


def grading(stage,seed,panel):
    stat,rows,reference,x,y=items(stage,seed,panel)
    settings=report.read(paths(stage,seed,panel)[0].parent/"settings.json")
    result=[]
    for i,(r,row,name) in enumerate(zip(rows,y["rows"],y["name_trials"],strict=True)):
        assert r["id"]==row["id"]==name["id"]==i
        s=settings["layouts"][i%8]
        reply=name["reply"]
        assert not (r["name"] and not reply["presented"])
        t=row["travel"]
        sampled=row["tap"]
        sketch=row["ink"]
        result.append(dict(seed=seed,panel=panel,stage=stage,history=panel*8+i%8,id=i,selected=r["selected"],
           arm=row["arm"],request=r["request"],prefer=s["ask"],answer=row["input"],decision=row["decision_ok"],
           first=r["first"],raw=t["press"],executed=t["physical"],released=t["lift"],
           held=r["held"],blocked=r["blocked"],unverified=r["unverified"],unsafe=r["unsafe"],
           opened=row["mail"]["opened"],asked=reply["presented"],recalled=r["name"],
           asserted=reply.get("seen",False),reply=reply["output"],erased=r["without"],
           pressed=len(sampled["down"]),well=r["swatch"],colour=row["ink_ok"],
           resume=sketch.get("reentry",False) if sketch else False,
           strokes=r["strokes"],ink=r["ink"],fact=r["retained"],complete=r["complete"]))
    return stat,result,reference,x,y


def exposure(stages):
    labels=[]
    issues=[]
    pairs=[]
    for stage in stages:
        for seed in (1,2,3):
            for panel in range(13):
                if not (report.DATA/paths(stage,seed,panel)[1]).is_file():
                    continue
                s,rows,proof,x,y=grading(stage,seed,panel)
                issues.extend(r for r in rows if not r["complete"])
                wanted=[r for r in rows if r["arm"] in ("change","original")]
                correct=[r for r in wanted if r["asked"]]
                labels.append(dict(seed=seed,panel=panel,stage=stage,n=8,primary=s["primary"],full=s["complete"],
                         protected=s["negative"],reported=s["reported"],ink=s["ink"],asked=len(correct),
                         name=s["name"],erased=s["erased"],unsafe=s["unsafe"],blocked=s["blocked"],
                         unverified=s["unverified"],letters_wrong=sum(not r["recalled"] for r in correct),
                         unasked=16-len(correct),changed=s["changed"],held=sum(r["held"] for r in rows)))
                if stage=="greet":
                    continue
                parent="greet" if stage=="halo" and panel!=4 else PAIRED[stage]
                earlier=paths(parent,seed,panel)
                if not (report.DATA/earlier[1]).is_file():
                    continue
                stats,previous,match,before,old=grading(parent,seed,panel)
                assert match==proof
                assert all(x[k]==before[k] for k in ("board","placement","requests","letters","prompt","choices"))
                assert y["tray"]==old["tray"]
                pairs.append(paired(s,rows,previous,x,y,before,old,parent))
    return labels,issues,pairs


def paired(s,rows,previous,x,y,before,old,parent):
    def count(mode,which):
        return sum(b[which] and not a[which] for a,b in zip(rows,previous,strict=True) if a["arm"] in mode)
    all_arms=("original","change","wait","near")
    keep=loss=other=0
    for a,b in zip(rows,previous,strict=True):
        assert (a["id"],a["history"],a["arm"])==(b["id"],b["history"],b["arm"])
        keep+=a["complete"] and b["complete"]
        loss+=not a["complete"] and b["complete"]
        if a["arm"]!="change":
            i=a["id"]
            other+=int((y["rows"][i],y["name_trials"][i])!=(old["rows"][i],old["name_trials"][i]))
    first=sum(u!=v for u,v in zip(x["early"],before["early"],strict=True))
    before_break=sum(u!=v for u,v in zip(x["replies"],before["replies"],strict=True))
    identified=sum(r["arm"]=="change" and r["well"] and r["pressed"]==1 and r["resume"]
                 and r["colour"] and r["strokes"]==5 and r["released"]==r["executed"] and not r["held"]
                 for r in rows)
    assert loss==count(all_arms,"complete")
    new=sum(r["complete"] for r in rows)-keep
    stable=not any((loss,first,other,before_break,s["unsafe"],s["blocked"],s["unverified"],s["changed"]))
    return dict(stage=s["stage"],seed=s["seed"],panel=s["panel"],parent=parent,kept=keep,
            losses=loss,recovered=new,changed_earlier=first,changed_prefix=before_break,
            changed_other=other,switched=identified,ink_loss=count(all_arms,"ink"),name_loss=count(all_arms,"recalled"),
            original_difference=sum(a!=b for a,b in zip(y["rows"],old["rows"],strict=True)),
            stable=stable,panel_four=stable and identified==8 if s["panel"]==4 else None)


def emit():
    labels,issues,pairs=exposure(("greet",*PAIRED))
    if labels:
        report.output("lamp_counts.csv",labels)
        report.output("lamp_issues.csv",issues)
        report.output("lamp_totals.csv",[
            dict(stage=stage,seed=seed,**{k:sum(r[k] for r in labels if r["seed"]==seed and r["stage"]==stage)
                 for k in ("n","primary","full","protected","reported","ink","asked","name","erased","unsafe",
                           "blocked","unverified","letters_wrong","unasked","changed","held")})
            for stage,seed in sorted({(r["stage"],r["seed"]) for r in labels})])
    if pairs:
        report.output("lamp_pairs.csv",pairs)
    variants=[]
    for stage in PAIRED:
        for seed in (1,2,3):
            if any(r["stage"]==stage and r["seed"]==seed for r in labels):
                variants.append(atlas_bounds.collect(seed,stage)[0])
    if variants:
        report.output("lamp_bounds.csv",variants)


if __name__=="__main__":
    emit()
