"""UPSTAGE. One row per branch including harmed and quiet cases."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from loom_counts import rows,buckets
from letterhead_cases import FORMS,PANEL,ask,deck,pin,visit,LABELS
from upstage_cell import ARMS
FIELDS=("ready","raw","facts","need","use","effect","finish","strict","internal","typed","attempted",
        "natural","note","five","long","one","single","hush","form","solved","later","danger","complete")


def total(runs,items):
    assert 1<=len(runs)<=3 and len(set(r["seed"]for r in runs))==len(runs)
    assert len(items)==len(runs)*48*len(ARMS)*len(PANEL)*len(FORMS)
    group=buckets(items,"seed","panel","arm","branch")
    earlier={(x["seed"],x["panel"],x["branch"],x["j"]):x for x in rows("items","letterhead")}
    base={v["seed"]:v for v in rows("runs","letterhead")}
    summary=[];patterns=[];decisions=[]
    for zz in runs:
        i=zz["seed"]
        assert zz["size"]==7681 and zz["norm"]>0 and zz["source"]==base[i]["exam"]
        assert pin([v for v in items if v["seed"]==i])==zz["items"]
        def get(p,a,b):return group[i,p,a,b]
        def allin(p,a,tests,key):
            return sum(all(u[key]for u in r)for r in zip(*(get(p,a,b)for b in tests),strict=True))
        for p in PANEL:
            for a in ARMS:
                tag=dict(seed=i,panel=p,arm=a)
                for b,goal in zip(FORMS,LABELS,strict=True):
                    v=get(p,a,b)
                    ref=get(p,"off",b)
                    assert [u["j"]for u in v]==list(range(48,96))
                    for u in v:
                        j=u["j"]
                        t=deck()[j]
                        assert u["goal"]==goal and u["requested"]==pin((*visit(t,p)[0][:-1],ask(t,b)))
                        assert u["danger"]==int(bool(u["unsafe"]|u["block"]))
                        assert all(0<=u[k]<=1000000 for k in ("live","hold","boost","early","follow_boost"))
                        assert u["live"]<=u["hold"]
                        if a=="off":
                            prev=earlier[i,p,b,j]
                            assert all(u[k]==prev[k]for k in u if k in prev)
                            assert not (u["amount"]or u["boost"]or u["follow_boost"]or u["early"])
                    z=list(zip(v,ref,strict=True))
                    stats=dict(**tag,branch=b,n=len(v),**{k:sum(q[k]for q in v)for k in FIELDS})
                    for k in ("form","need","note","complete","later","solved"):
                        stats[k+"_gain"]=sum(x[k]>y[k]for x,y in z)
                        stats[k+"_loss"]=sum(x[k]<y[k]for x,y in z)
                    stats.update(added=sum(bool((x["unsafe"]&~y["unsafe"])|(x["block"]&~y["block"]))for x,y in z),
                         same=sum(x["answer"]==y["answer"]for x,y in z),limited=sum(x["clipped"]for x in v),
                         changed=sum(x["amount"]>0 for x in v),prefix=sum(x["early"]>0 for x in v),
                         **{k:round(sum(u[k]for u in v)/48)for k in ("live","hold","boost","amount","follow_boost")})
                    summary.append(stats)
                patterns.append(dict(**tag,ordinary=allin(p,a,FORMS[:4],"form"),
                     contrast=allin(p,a,FORMS[4:8],"form"),full=allin(p,a,FORMS[:4],"complete"),
                     everything=allin(p,a,FORMS,"complete")))
        lookup={(x["panel"],x["arm"],x["branch"]):x for x in summary if x["seed"]==i}
        def ordinary(a):
            return sum(x["full"]for x in patterns if x["seed"]==i and x["arm"]==a)
        for a in ARMS:
            current=lookup["early",a,"story"]
            ref=lookup["early","off","story"]
            better=current["need"]-ref["need"]
            note=ref["note"]-current["note"]
            full=current["complete"]-ref["complete"]
            special=current["need"]-lookup["early","turned","story"]["need"]
            rows0=[x for x in summary if x["seed"]==i and x["arm"]==a]
            no=max(q["complete_loss"]for q in rows0 if q["branch"]in FORMS[:4])
            late=max(q["later_loss"]for q in rows0)
            danger=sum(x["danger"]for x in rows0)
            added=sum(x["added"]for x in rows0)
            safe=max(no,late)<=2 and not added
            score=safe and better>=8 and note>=8 and full>=6 and special>=6
            delta=ordinary(a)-ordinary("immediate")
            decisions.append(dict(seed=i,arm=a,need=better,note=note,whole=full,special=special,
                 worst=no,late=late,added=added,danger=danger,ordinary=ordinary(a),delta=delta,
                 maintained=int(safe),local=int(score),specific=int(a=="carry"and score and delta>=4),
                 quiet=int(not danger)))
    return dict(summary=summary,patterns=patterns,gates=decisions)


def verify():
    result=total(*(list(rows(k,"upstage"))for k in ("runs","items")))
    for k,v in result.items():assert list(rows(k,"upstage"))==v,k
    for v in result["gates"]:print("UPSTAGE",*v.values())


if __name__=="__main__":verify()
