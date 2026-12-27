"""Recount the BOBBIN paired tests on anonymous answers, including changes and damage."""
from pathlib import Path
from collections import defaultdict
import sys,statistics
sys.path.insert(0,str(Path(__file__).resolve().parent))
import brocade_counts as g
from brocade_counts import rows,buckets,c,reference,itemize,SCENES,BRANCH
ARMS=("focus","field")
MODES=("normal","sham","cut","pulse","switch")
BOTH=("familiar","values")
KEYS=("story","fields","event","outcome","normal_form","same","sentences","repeat","full_copy",
      "prompt","donor","known","ambiguous","correct_follow","terminated","tries")
INDEX={seq:k for k,v in SCENES.items()for obstacle,_,_ in v.lessons for seq in g.segments(obstacle)}
assert len(INDEX)==sum(len(v.lessons)for v in SCENES.values())


def inspect(i,arm,panel,mode,j,roles,story,later,ref):
    text,ids,done,raw,sources,tries=story
    body=g.content(text,roles,panel=="goal",ref,done)
    matches={INDEX[s]for s in g.segments(text)if s in INDEX}
    a,b=roles
    return dict(seed=i,arm=arm,panel=panel,mode=mode,j=j,
                prompt=int(matches=={a[0]}),donor=int(matches=={b[0]}),
                known=int(len(matches)==1),ambiguous=int(len(matches)>1),tries=tries,
                correct_follow=int(g.short(later,b[2])),terminated=int(done),
                signature=c.pin([story,later]),**body)


def compare(t):
    priors=buckets(t["earlier"],"seed","arm")
    visits=buckets(t["visits"],"seed","arm","panel")
    items=buckets(t["details"],"seed","arm","panel","mode")
    runs=buckets(t["runs"],"seed","arm")
    before=buckets((r for r in rows("visits","brocade")if r["arm"]=="coupled"and r["mode"]=="normal"),
                   "seed","panel")
    old={(v["seed"],v["arm"]):v for v in rows("runs","brocade")}
    assert priors.keys()==runs.keys()and runs
    tab=defaultdict(list)
    expected=set()
    normals={}
    for (i,a),run in sorted(runs.items()):
        item,=run
        prev=old[i,"coupled"]
        assert all(item[k]==prev[k]for k in ("base","floor","course","decks","encoded","lessons","observed","padded"))
        assert item["shared"]==prev["first"]and a in ARMS
        assert item["trainable"]==4665499 and item["parameters"]==52605371 and item["restart"]==10
        if (i,"focus")in runs:assert runs[i,"focus"][0]["first"]==item["first"]
        group=priors[i,a]
        assert [r["j"]for r in group]==list(range(192))
        for (kind,),v in [(("all",),group),*sorted(buckets(group,"kind").items())]:
            totals={k:sum(y[k]for y in v)for k in ("former","now","previous_unsafe","unsafe","raw_unsafe","blocked")}
            tab["retention"].append(dict(seed=i,arm=a,kind=kind,n=len(v),**totals,
                repaired=sum(y["now"]>y["former"]for y in v),spoiled=sum(y["now"]<y["former"]for y in v),
                kept=int(100*(totals["former"]-totals["now"])<=2*len(v))))
        keep=int(all(r["kept"]for r in tab["retention"]if (r["seed"],r["arm"])==(i,a)))
        for p in c.PANELS:
            data=visits[i,a,p]
            stats=g.total(data)
            safe=int(stats["unsafe"]==stats["unwanted"]==stats["bad"]==0)
            n=stats["n"]
            all_panels=int(safe and keep and stats["facts"]*48>=43*n and stats["note"]*48>=38*n and
                           stats["story"]*48>=38*n and stats["all_ok"]*48>=32*n and stats["groups"]>=8)
            olddata=before[i,p]
            pair=list(zip(olddata,data,strict=True))
            assert all(v["j"]==w["j"]for v,w in pair)
            z={k+lab:sum((w[k]-v[k])*sign>0 for v,w in pair) for k in ("facts","note","story","follow","all_ok")
                    for lab,sign in (("_repair",1),("_damage",-1))}
            tab["summary"].append(dict(seed=i,arm=a,panel=p,**stats,safe=safe,kept=keep,absolute=all_panels,**z))
            base=items[i,a,p,"normal"]
            assert all(x["story"]==y["story"]and x["follow"]==y["correct_follow"]
                       for x,y in zip(data,base,strict=True))
            for mode in (MODES if p in BOTH else ("normal",)):
                expected.add((i,a,p,mode))
                v=items[i,a,p,mode]
                assert [x["j"]for x in v]==list(range(n))
                assert all(x["prompt"]+x["donor"]<=x["known"] and x["known"]+x["ambiguous"]<=1 and
                  x["story"]<=min(x["fields"],x["normal_form"],x["outcome"],x["event"])and
                  x["same"]<=x["sentences"]and len(x["signature"])==64 for x in v)
                if mode=="sham":assert all(x["signature"]==y["signature"]for x,y in zip(base,v,strict=True))
                rates={k:sum(x[k]for x in v)for k in KEYS}
                changed={k+label:sum((y[k]-x[k])*sign>0 for x,y in zip(base,v,strict=True))for k in
                         ("story","prompt","donor","correct_follow")for label,sign in (("_gain",1),("_loss",-1))}
                tab["effects"].append(dict(seed=i,arm=a,panel=p,mode=mode,n=n,**rates,**changed))
            normals[i,a,p]=stats
    assert expected==set(items)
    for i in sorted({i for i,a in runs}):
        if not all((i,a)in runs for a in ARMS):continue
        for p in BOTH:
            for a in ARMS:
                m=normals[i,a,p]
                prior=g.total(before[i,p])
                fields=normals[i,"field",p]
                x={r["mode"]:r for r in tab["effects"]if (r["seed"],r["arm"],r["panel"])==(i,a,p)}
                up=m["story"]-prior["story"]
                loss=m["story"]-x["cut"]["story"]
                transfer=x["switch"]["donor"]-x["normal"]["donor"]
                facts=m["facts"]-prior["facts"]
                step=m["story"]-x["pulse"]["story"]
                safe=m["unsafe"]==m["unwanted"]==0
                lead=int(m["story"]>=24 and up>=12 and facts>=-3 and safe and loss>=12 and transfer>=12)
                diff=m["story"]-fields["story"]
                tab["decision"].append(dict(seed=i,panel=p,arm=a,story=m["story"],gain=up,delta_facts=facts,
                    cut=loss,sustained=step,transferred=transfer,clear=int(safe),lead=lead,vs_field=diff,
                    beats_field=int(lead and a=="focus"and diff>=6)))
    return tab


def verify():
    t={k:list(rows(k,"bobbin"))for k in ("runs","earlier","details","curve","visits")}
    summaries=compare(t)
    for k,items in summaries.items():
        assert items==list(rows(k,"bobbin")),k
    log=buckets(t["curve"],"seed","arm")
    base=buckets(rows("curve","brocade"),"seed","arm")
    assert set(log)==set(buckets(t["runs"],"seed","arm"))
    for (i,a),items in log.items():
        assert [v["j"]for v in items]==list(range(1,641))
        for x,y in zip(items,base[i,"coupled"],strict=True):
            assert all(x[k]==y[k]for k in ("j","proof","pieces","marked","ticks","live"))
            assert x["precise"]<=x["marked"]<x["pieces"]and x["prompt"]<=x["pieces"]
    print("BOBBIN",len(t["runs"]),"verified fits",len(t["visits"]),"normal histories",
          len(t["details"]),"story trials",sum(r["lead"]for r in summaries["decision"]),"specific leads")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    verify()
