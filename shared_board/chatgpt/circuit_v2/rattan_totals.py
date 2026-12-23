"""Integer-only RATTAN outcomes and prespecified comparisons."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import foreshadow_totals as g

ORDER=("old","live","pooled","shuffled","linked")
EFFECT=("linked",)


def table(t,k,i,arm):
    return [z for z in t[k]if z["seed"]==i and z["arm"]==arm]


def panels(t,i,arm):
    key=dict(seed=i,arm=arm)
    for form in g.CONDITIONS:
        v=[z for z in table(t,"items",i,arm)if z["form"]==form]
        assert len(v)==96 and {(z["j"],z["change"])for z in v}=={(a,b)for a in range(24)for b in range(4)}
        def group(k):return sum(all(x[k]for x in v if x["j"]==j)for j in range(24))
        parts=g.total(v,g.SCORE if form=="far"else g.SCORE+("aside","instant","delayed"))
        matched={(z["j"],z["change"])for z in v if z["first_job"]==z["occupation"]}
        both=sum((j,k)in matched and (j,k^2)in matched for j in range(24)for k in (0,1))
        t["panels"].append(dict(**key,form=form,n=len(v),**parts,heard=len(matched),first_pairs=both,
                   groups=group("event"),harder=group("rigorous"),answers=group("short_all")))
        if arm in EFFECT:
            for mode in ("sham","owner","transfer"):
                z=[a for a in table(t,"swaps",i,arm)if a["mode"]==mode and a["form"]==form]
                assert len(z)==96 and (mode!="sham"or all(x["changed"]==0 for x in z))
                t["intervention"].append(dict(**key,form=form,mode=mode,n=96,**g.total(z,g.SWAPS)))
    for e in g.EDITS:
        u=[x for x in table(t,"later",i,arm)if x["edit"]==e]
        assert len(u)==len({(x["j"],x["change"])for x in u})==32
        t["interrupt"].append(dict(**key,edit=e,n=32,**g.total(u,g.LATE)))
    for task in g.OLD:
        by=lambda a:{z["j"]:z["exact"]for z in table(t,"old",i,a)if z["task"]==task}
        x=by("old")
        y=by(arm)
        assert x.keys()==y.keys()==set(range(24))
        good=sum(y[j]>x[j]for j in x)
        bad=sum(y[j]<x[j]for j in x)
        t["skills"].append(dict(**key,task=task,n=24,earlier=sum(x.values()),now=sum(y.values()),
                   repairs=good,spoils=bad,pass_old=int(bad-good<=1 and (task!="stop"or not bad))))


def paired(t,i,arms):
    def barrier(left,right):
        where=lambda a:{(z["edit"],z["j"],z["change"]):z for z in table(t,"later",i,a)}
        a=where(left)
        b=where(right)
        assert len(a)==128 and a.keys()==b.keys()
        new=sum(a[k][phase]<b[k][phase]for k in a for phase in ("quiet1","quiet2"))
        cancel=sum(a[k]["leak"]>b[k]["leak"]for k in a if k[0]=="cancel")
        bad=sum(z["spoils"]for z in table(t,"skills",i,left)if z["task"]=="stop")
        count=lambda by:sum(z["whole"]for z in by.values()if z["edit"]!="cancel")
        return dict(new_noise=new,new_after_cancel=cancel,new_stop_loss=bad,positive=count(a),prior=count(b),
                    safe=int(new==cancel==bad==0 and count(a)>=count(b)))
    if "linked"not in arms:return
    left="linked"
    complete=set(arms)==set(ORDER)
    keep=int(all(x["pass_old"]for x in table(t,"skills",i,left)))
    quiet=barrier(left,"old")
    overall=keep and quiet["safe"]
    for f in g.CONDITIONS:
        p={a:next(z for z in table(t,"panels",i,a)if z["form"]==f)for a in arms}
        a,b=p[left],p["old"]
        s={z["mode"]:z for z in table(t,"intervention",i,left)if z["form"]==f}
        for swapped in s.values():
            assert swapped["original"]==a["event"]
            assert a["event"]+swapped["repaired"]-swapped["spoiled"]==swapped["event"]
        causal=max(s["transfer"]["event"],s["owner"]["event"])<=a["event"]-5
        retain=all(a[k]>=b[k]-3 for k in g.READS+(()if f=="far"else ("delayed",))) and a["structure"]>=b["structure"]-5
        reuse=a["lines"]>0 and b["lines"]>0 and 10*(a["copied"]*b["lines"]-b["copied"]*a["lines"])<=a["lines"]*b["lines"]
        paired="pooled"in p and a["first_pairs"]>=p["pooled"]["first_pairs"]+5
        enough=bool(causal and retain and reuse and paired and a["rigorous"]>=10 and a["groups"]>=3)
        for against in ORDER[:-1]:
            if against not in arms:continue
            lookup=lambda arm:{(z["j"],z["change"]):z for z in table(t,"items",i,arm)if z["form"]==f}
            x,y=lookup(left),lookup(against)
            assert len(x)==96 and x.keys()==y.keys()
            good=sum(x[k]["event"]>y[k]["event"]for k in x)
            bad=sum(x[k]["event"]<y[k]["event"]for k in x)
            enough &= good-bad>=10
            t["compare"].append(dict(seed=i,arm=left,against=against,form=f,n=len(x),
               local=a["event"],other=p[against]["event"],repairs=good,spoils=bad,
               identical=sum(x[k]["fingerprint"]==y[k]["fingerprint"]for k in x),
               pair_gain=a["first_pairs"]-p[against]["first_pairs"],gain=good-bad))
        t["gates"].append(dict(seed=i,arm=left,form=f,retained=int(retain),reuse=int(reuse),
             cause=int(causal),roles=int(paired),events=a["event"],tight=a["rigorous"],groups=a["groups"],
             owner=s["owner"]["event"],tool=s["transfer"]["event"],complete_controls=int(complete),gate=int(enough and complete)))
        overall &= enough
    t["decision"].append(dict(seed=i,arm=left,complete_controls=int(complete),keep=keep,**quiet,
                       meets=int(complete and overall)))
