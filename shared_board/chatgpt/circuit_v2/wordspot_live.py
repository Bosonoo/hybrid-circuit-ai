"""WORDSPOT. Free production, scoring and matched regressions. No model required."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from keystone_counts import PIN,rows,buckets,pin,deck,KEYS,TESTS,pair,delta
from wordspot_counts import VIEWS,verify as admission
import promptbook_counts as test
STUDY="wordspotlive"
COMPARE=(("evidence","ordinary"),("evidence","displaced"),("displaced","ordinary"))


def total(writers,answers,exams,items):
    assert admission()
    base=buckets([r for r in rows("writers","keystone")if r["arm"]=="before"],"seed")
    assert pin(deck())==PIN
    runs=buckets(writers,"seed","arm")
    tests=buckets(answers,"seed","arm")
    assert len(runs)==len(tests)==len(writers)
    tables=[]
    changes=[]
    for (i,a),single in runs.items():
        r,=single
        assert a in VIEWS
        fit,=base[i,]
        assert r["deck"]==PIN and r["n"]==52631190
        assert all(r[k]==fit[k]for k in ("model","base","last","fit","purpose","carry","read"))
        x=tests[i,a]
        assert pin(x)==r["items"]and [v["j"]for v in x]==list(range(48))
        assert all(v["mode"]=="both"for v in x)
        values={k:sum(v[k]for v in x)for k in KEYS}
        for k in ("prior","fields","story","complete"):
            values[k+"_pairs"]=sum(pair([v[k]for v in x]))
        tables.append(dict(seed=i,arm=a,**values))
    export=dict(summary=tables)
    if not writers:return export
    assert {k for k in runs}=={(r["seed"],r["arm"])for r in exams}
    for r in exams:
        t,=runs[r["seed"],r["arm"]]
        assert all(r[k]==t[k]for k in ("model","exam"))
    value=test.total(exams,items)
    export.update({"choice_"+k:v for k,v in value.items()})
    earlier=[r for r in rows("answers","keystone")if r["arm"]=="before"]
    tests.update(buckets(earlier,"seed","arm"))
    prompts=buckets([*items,*rows("items","promptbook")],"seed","arm","group")
    for i in (1,2,3):
        for new,old in COMPARE:
            if (i,new)not in tests or (i,old)not in tests:continue
            left=tests[i,old]
            right=tests[i,new]
            assert [r["ask"]for r in left]==[r["ask"]for r in right]
            assert all(runs[i,new][0][k]==runs[i,old][0][k]for k in ("source","model"))
            for key in TESTS:
                field=key.removesuffix("_pairs")
                x,y=([v[field]for v in q]for q in (left,right))
                if key.endswith("_pairs"):x,y=pair(x),pair(y)
                changes.append(delta(i,"earlier",old,new,key,x,y))
            for mode in test.MODES:
                v,w=prompts[i,old,mode],prompts[i,new,mode]
                assert v and [r["cue"]for r in v]==[r["cue"]for r in w]
                for key in ("problem","effect","facts","whole","later","strict","silent"):
                    x,y=([r[key]for r in lot]for lot in (v,w))
                    changes.append(delta(i,mode,old,new,key,x,y))
                    if mode=="withdraw":continue
                    a,b=([int(all(r[key]for r in h))for h in buckets(lot,"j").values()]for lot in (v,w))
                    changes.append(delta(i,mode,old,new,key+"_groups",a,b))
    gates=[]
    delivered=buckets(tables,"seed","arm")
    choices=buckets(value["decision"],"seed","arm")
    for i in sorted({r["seed"]for r in tables}):
        unchanged,control,evidence=VIEWS
        earlier=tests[i,"before"]
        replay=tests[i,unchanged]
        same=lambda x,y:dict(x,arm="before")==dict(y,arm="before")
        assert all(same(x,y)for x,y in zip(earlier,replay,strict=True))
        assert all(same(x,y)for m in test.MODES for x,y in zip(prompts[i,"before",m],prompts[i,unchanged,m],strict=True))
        def n(a,k):return sum(v[k]for m in test.MODES if m!="withdraw"for v in prompts[i,a,m])
        def gained(a,k):return n(evidence,k)-n(a,k)
        facts,events=[gained(unchanged,k)for k in ("facts","strict")]
        other,sham=[gained(control,k)for k in ("facts","strict")]
        benefit=facts>=20 and events>=12 and other>=10 and sham>=6
        losses=[r["down"]for r in changes if r["task"]=="earlier"and r["seed"]==i and
                (r["arm"],r["base"])==(evidence,unchanged)and r["metric"]not in ("raw","excess")]
        maximum=max(losses)
        now=choices[i,evidence][0]
        before=choices[i,unchanged][0]
        a=delivered[i,evidence][0]
        b=delivered[i,unchanged][0]
        harm=sum(max(0,now[k]-before[k])for k in ("opening","withdraw","blocked"))
        extra=sum(max(0,a[k]-b[k])for k in ("raw","excess","bad","goal_bad"))+max(0,b["goal_open"]-a["goal_open"])
        safe=not (harm or extra)
        useful=benefit and safe and maximum<=2
        gates.append(dict(seed=i,ordinary_facts=n(unchanged,"facts"),sham_facts=n(control,"facts"),
                    evidence_facts=n(evidence,"facts"),ordinary=n(unchanged,"strict"),displaced=n(control,"strict"),
                    evidence=n(evidence,"strict"),gain=events,over_displaced=sham,extra=extra,harms=harm,
                    worst_loss=maximum,benefit=int(benefit),passed=int(useful),absolute=now["passes"]))
    export.update(changes=changes,gates=gates)
    return export


def verify():
    data=[list(rows(k,STUDY))for k in ("writers","answers","runs","items")]
    result=total(*data)
    for k,v in result.items():assert list(rows(k,STUDY))==v,k
    for r in result["gates"]:print("WORDSPOT",r)


if __name__=="__main__":verify()
