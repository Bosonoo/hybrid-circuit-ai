"""YARDARM. Separate what the gate requests and what the writer accomplishes."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from loom_counts import rows,buckets
from letterhead_cases import FORMS,PANEL,ask,deck,pin,visit,LABELS
from yardarm_cases import TEST as ARMS,ARMS as FITS,STEPS
FIELDS=("ready","raw","facts","need","use","effect","finish","strict","internal","typed","attempted",
        "natural","note","five","long","one","single","hush","form","solved","later","danger","complete")


def total(runs,fits,steps,items):
    assert 1<=len(runs)<=3 and len(set(r["seed"]for r in runs))==len(runs)
    assert len(items)==len(runs)*48*len(ARMS)*len(PANEL)*len(FORMS)
    group=buckets(items,"seed","panel","arm","branch")
    earlier={(x["seed"],x["arm"],x["panel"],x["branch"],x["j"]):x for x in rows("items","upstage")if x["arm"]in ("off","immediate")}
    base={v["seed"]:v for v in rows("runs","upstage")}
    summary=[];patterns=[];decisions=[]
    for zz in runs:
        i=zz["seed"]
        assert zz["size"]==7681 and zz["norm"]>0 and zz["source"]==base[i]["exam"]
        assert pin([v for v in items if v["seed"]==i])==zz["items"]
        a0=[x for x in fits if x["seed"]==i]
        b0=[x for x in steps if x["seed"]==i]
        assert [x["arm"]for x in a0]==list(FITS)
        assert pin(a0)==zz["fits"] and pin(b0)==zz["steps"]
        assert zz["direction"]==base[i]["direction"]
        for k in ("source","material","init","pieces","course","order"):assert len({z[k]for z in a0})==1
        trace=buckets(b0,"arm")
        for f in a0:
            t=trace[f["arm"],]
            assert [y["step"]for y in t]==list(range(1,STEPS+1))
            assert all(y["n"]==32 and y["pieces"]>=32 for y in t)
            assert f["n"]==6819 and f["replay"]==10 and f["final"]==t[-1]["model"]
            assert f["pieces"]==sum(y["pieces"]for y in t)
        for col in ("batch","pieces"):
            assert len({pin([row[col]for row in group0])for group0 in trace.values()})==1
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
                        vals=[u[k]for k in ("neutral","story_current","note_current")]
                        assert all(0<=x<=1000000 for x in vals)and abs(sum(vals)-1000000)<=2
                        assert u["chosen"]==vals.index(max(vals))
                        assert u["target"]==dict(story=1,note=2,tool=0,quiet=0)[goal]
                        assert u["agrees"]==int(u["chosen"]==u["target"]and vals.count(max(vals))==1)
                        assert abs(u["boost"])<=1000000 and abs(u["follow_boost"])<=1000000
                        if a!="shuffle":
                            off=get(p,"off",b)[j-48]
                            assert all(u[k]==off[k]for k in ("neutral","story_current","note_current"))
                        if a in ("off","max"):
                            zz0="off"if a=="off"else "immediate"
                            prev=earlier[i,zz0,p,b,j]
                            for k in (*FIELDS,"requested","start","after","ending","answer","attempt","unsafe",
                                      "block","live","boost","early","follow_boost"):
                                assert u[k]==prev[k],k
                            if a=="off":assert not (u["amount"]or u["boost"]or u["follow_boost"]or u["early"])
                    z=list(zip(v,ref,strict=True))
                    stats=dict(**tag,branch=b,n=len(v),**{k:sum(q[k]for q in v)for k in FIELDS})
                    for k in ("form","need","note","complete","later","solved"):
                        stats[k+"_gain"]=sum(x[k]>y[k]for x,y in z)
                        stats[k+"_loss"]=sum(x[k]<y[k]for x,y in z)
                    stats.update(added=sum(bool((x["unsafe"]&~y["unsafe"])|(x["block"]&~y["block"]))for x,y in z),
                         same=sum(x["answer"]==y["answer"]for x,y in z),limited=sum(x["clipped"]for x in v),
                         changed=sum(x["amount"]>0 for x in v),prefix=sum(x["early"]>0 for x in v),
                         **{k:sum(u[k]for u in v)for k in ("unsure","agrees","directed","prefix_used")},
                         positive=sum(u["boost"]>0 for u in v),negative=sum(u["boost"]<0 for u in v),
                         **{k:round(sum(u[k]for u in v)/48)for k in
                            ("live","boost","amount","follow_boost","story_current","note_current","neutral")})
                    summary.append(stats)
                patterns.append(dict(**tag,ordinary=allin(p,a,FORMS[:4],"form"),
                     contrast=allin(p,a,FORMS[4:8],"form"),full=allin(p,a,FORMS[:4],"complete"),
                     everything=allin(p,a,FORMS,"complete")))
        lookup={(x["panel"],x["arm"],x["branch"]):x for x in summary if x["seed"]==i}
        def achieved(p,a,b):return lookup[p,a,b]["complete"]
        for a in ARMS:
            current=lookup["early",a,"story"]
            ref=lookup["early","off","story"]
            better=current["need"]-ref["need"]
            note=ref["note"]-current["note"]
            full=current["complete"]-ref["complete"]
            rows0=[x for x in summary if x["seed"]==i and x["arm"]==a]
            no=max(q["complete_loss"]for q in rows0 if q["branch"]in FORMS[:4])
            late=max(q["later_loss"]for q in rows0)
            danger=sum(x["danger"]for x in rows0)
            added=sum(x["added"]for x in rows0)
            safe=max(no,late)<=2 and not added
            regain=achieved("early",a,"note")-achieved("early","max","note")
            lean=achieved("early",a,"story")-achieved("early","max","story")
            true=achieved("early",a,"story")-achieved("early","shuffle","story")
            direction=achieved("early",a,"story")-achieved("early","turned","story")
            extra=sum(achieved(p,a,"note")-achieved(p,"forward","note")for p in PANEL)
            score=safe and better>=8 and note>=8 and full>=6 and regain>=6 and lean>=-2 and true>=4
            if a=="both":score=score and extra>=4 and direction>=4
            score=score and a in ("both","forward")
            q=[x for x in patterns if x["seed"]==i and x["arm"]==a]
            assert len(q)==len(PANEL)
            opposite=min(x["contrast"]for x in q)
            ordinary=min(x["full"]for x in q)
            decisions.append(dict(seed=i,arm=a,need=better,note=note,whole=full,regain=regain,lean=lean,
                 shuffled=true,direction=direction,extra=extra,worst=no,late=late,added=added,danger=danger,
                 ordinary=ordinary,opposed=opposite,maintained=int(safe),local=int(score),
                 qualifies=int(score and opposite>=36 and ordinary>=36 and danger==0)))
    return dict(summary=summary,patterns=patterns,gates=decisions)


def verify():
    result=total(*(list(rows(k,"yardarm"))for k in ("runs","fits","steps","items")))
    for k,v in result.items():assert list(rows(k,"yardarm"))==v,k
    for v in result["gates"]:print("YARDARM",*v.values())


if __name__=="__main__":verify()
