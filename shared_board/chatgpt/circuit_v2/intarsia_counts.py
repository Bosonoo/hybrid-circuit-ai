"""INTARSIA. Crossed training and use on paired requests, no model required."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from keystone_counts import PIN,rows,buckets,pin,deck,KEYS,pair
import promptbook_counts as test

ARMS=("uniform","select")
DEPTH={"select":12}
RAW=("writers","answers","runs","items","fits","steps")
POSITION=["2884bed774e7886746a8aec65d7647f7369440ad57d1ba953410d69a7eea4b31","286940a911fa3374958c08af1bb8d46f81ab7c14effd28eb169017548e7a70d3","8fe1189b94dd25bf58e5fdc2a6e2e73dfa3e6d2cd867ff9af2cffc24204dcf56"]
DOSES=((731758,1104896,250837,53167),(733728,1105408,250963,53100),
       (732693,1102336,251411,53314))


def training(fits,steps):
    data=buckets(steps,"seed","arm")
    assert len(data)==len(fits)and fits
    pairs={}
    refsteps=buckets(rows("steps","foyer"),"seed","arm")
    refcourse=buckets(rows("fits","foyer"),"seed","arm")
    for r in fits:
        i,a=tag=r["seed"],r["arm"]
        assert a=="select" and i in (1,2,3)
        x=data[tag]
        assert r["layer"]==DEPTH[a] and r["first"]==0
        assert r["total"]==52721688 and r["adjust"]==4734929 and r["replay"]==10
        assert [v["j"]for v in x]==list(range(1,641))
        assert all(v["ticks"]%256==0 and v["live"]<=v["ticks"]for v in x)
        assert pin(x)==r["series"]
        assert [v["j"]for v in x if v["probe"]]==[1,100,110,320,640]
        ref,=[u for u in rows("writers","keystone")if u["seed"]==i and u["arm"]=="before"]
        assert ref["model"]==r["anchor"]
        assert tuple(sum(s[k]for s in x)for k in ("live","ticks","pieces","marked"))==DOSES[i-1][:4]
        assert pin([v["indexes"]for v in x])==POSITION[i-1]
        slow,=refcourse[i,"slow"]
        assert all(slow[k]==r[k]for k in ("start","prior","alpha","material","course","tokens","adjust"))
        ref,=[o for o in rows("fits","overture")if o["seed"]==i and o["arm"]=="contrast"]
        assert slow["fixed"]==r["legacy"]==ref["fixed"] and r["old"]==ref["model"]
        assert r["start"]==ref["start"] and r["fixed"]!=r["legacy"]
        ref_ticks=[t for t in rows("steps","overture")if t["seed"]==i and t["arm"]=="contrast"]
        assert [t["sample"]for t in x]==[t["sample"]for t in ref_ticks]
        assert all(x[0][name]==ref_ticks[0][name]for name in ("original","emphasis","contrast","indexes"))
        assert sum(t["return_grad"]>0 for t in x)==640
        ctrl=refsteps[i,"slow"]
        for v,q in zip(x,ctrl,strict=True):
            assert all(v[k]==q[k]for k in ("sample","j","live","ticks","pieces","marked"))
            add=(v["emphasis"]+v["contrast"])/2
            assert abs(v["original"]+.25*add-v["loss"])<=4
            assert 0<=v["wired"]<=v["choices"]==1+v["j"]%2
        assert x[0]["original"]==ctrl[0]["loss"]
        assert all(x[0][k]==ctrl[0][k]for k in ("terms","prompt","precise","source"))
        pairs[tag]=r
    return pairs


def effects(all_sets,main):
    gates=[];changes=[]
    combined={}
    for pop in all_sets:
        people,goals,sums,decisions=pop
        for k,arm in ((v,m)for v in main for m in ARMS):
            account=people[k,arm]
            requests=goals[k,arm]
            c=sums[k,arm]
            assert [r["j"]for r in account]==list(range(48))
            choices={(r["j"],r["branch"]):r for r in requests}
            assert len(choices)==216
            combined.setdefault(k,[]).append(dict(person=account,goals=requests,sums=c,decision=decisions[k,arm]))
    for i in sorted(main):
        slots=combined[i]
        assert len(slots)==4
        for t in slots:
            for rows_,cols in (("person",("ask","wanted")),("goals",("j","branch","cue"))):
                assert all(all(a[c]==b[c]for c in cols)for a,b in zip(slots[0][rows_],t[rows_],strict=True))
        def scores(t):
            def get(g):return [r for r in t["goals"]if r["group"]==g]
            flips=buckets(get("change"),"j")
            assert len(flips)==24 and all(len(v)==2 for v in flips.values())
            def paired(key):
                return sum(all(x[key]for x in u)for u in flips.values())
            return dict(need=paired("problem"),whole=paired("whole"),
                   ordinary=sum(r["strict"]for r in get("cue")),fresh=sum(r["strict"]for r in get("fresh")),
                   **{k:t["sums"][k]for k in ("prior","chat","complete")})
        # Stable keys guarantee this order even if a source file's row order changes.
        u,v,q,s=map(scores,slots)
        assert s["whole"]==slots[3]["decision"]["complete_change"]
        for phase,t in enumerate(slots[:3]):
            for j,(var,group,cols)in enumerate((("person","earlier",("prior","chat","complete")),
                      *(("goals",g,("facts","problem","effect","strict","whole","later"))for g in test.MODES))):
                def select(item):
                    return [r for r in item[var]if var=="person"or r["group"]==group]
                old,new=map(select,(t,slots[3]))
                for col in cols:
                    for by in range(1+int(j!=0)):
                        def cast(seq):
                            if not by:return [r[col]for r in seq]
                            return [int(all(r[col]for r in part))for part in buckets(seq,"j").values()]
                        a,b=cast(old),cast(new)
                        changes.append(dict(seed=i,comparison=("uu","us","su")[phase],group=group,metric=col,
                             together=by,count=len(a),prior=sum(a),now=sum(b),repair=sum(y>x for x,y in zip(a,b)),
                             spoil=sum(y<x for x,y in zip(a,b))))
        def risks(ref):
            old=slots[ref]
            increased=0
            for kind,keys in (("person",("raw","excess","bad","goal_bad")),
                               ("goals",("blocked","story_bad","next_bad","open_bad"))):
                for t,z in zip(old[kind],slots[3][kind],strict=True):
                    increased+=int(any(z[c]>t[c]for c in keys)or
                        (z["goal_open"]<t["goal_open"]if kind=="person"else
                         z["ready"]<t["ready"]or z["group"]=="withdraw"and z["silent"]<t["silent"]))
            return increased
        gain={k:s[k]-u[k]for k in s}
        result=slots[3]["decision"]
        ok=gain["need"]>=6 and gain["whole"]>=3 and min(gain.values())>=-2
        specific=min(s["whole"]-v["whole"],s["whole"]-q["whole"])>=2
        safe=not risks(0) and not result["withdraw"]
        gates.append(dict(seed=i,uu=u["whole"],us=v["whole"],su=q["whole"],ss=s["whole"],
                         changes=s["need"],**gain,train=s["whole"]-v["whole"],use=s["whole"]-q["whole"],
                         interaction=s["whole"]-v["whole"]-q["whole"]+u["whole"],
                         need_interaction=s["need"]-v["need"]-q["need"]+u["need"],
                         risk=risks(0),risk_same=risks(1),risk_course=risks(2),
                         withdrawn=result["withdraw"],increment=int(ok and safe),
                         specific=int(specific),absolute=result["passes"],
                         passed=int(ok and safe and specific and result["passes"])))
    return gates,changes


def total(writers,answers,runs,items,fits,steps):
    trained=training(fits,steps)
    assert pin(deck())==PIN
    seeds=sorted(i for i,a in trained)
    all_sets=[]
    for previous in (True,False):
        def table(k,x):
            if previous:return [v for v in rows(k,"followspotlive")if v["seed"]in seeds]
            return x
        people=buckets(table("answers",answers),"seed","arm")
        tasks=buckets(table("items",items),"seed","arm")
        refs=buckets(table("writers",writers),"seed","arm")
        results=test.total(table("runs",runs),table("items",items))
        flags={(t["seed"],t["arm"]):t for t in results["decision"]}
        assert set(people)==set(tasks)==set(refs)==set(flags)=={(i,a)for i in seeds for a in ARMS}
        summary={}
        for i in seeds:
            assert refs[i,"select"][0]["model"]==refs[i,"uniform"][0]["model"]
            for a in ARMS:
                t,=refs[i,a]
                state=trained[i,"select"]
                assert t["n"]==52721688 and t["filter"]==state["selector"]and t["deck"]==PIN
                if not previous:
                    assert t["trained"]==state["model"] and t["single"]==state["final"]
                    c,=[r for r in runs if r["seed"]==i and r["arm"]==a]
                    assert c["model"]==t["model"] and c["exam"]==t["exam"]
                    old,=all_sets[0][-1][i,a]
                    assert all(t[k]==old[k]for k in ("comparison","filter","inherited","control"))
                live=people[i,a]
                assert pin(live)==t["items"]
                counts={k:sum(v[k]for v in live)for k in KEYS}
                for k in ("prior","fields","story","complete"):counts[k+"_pairs"]=sum(pair([r[k]for r in live]))
                summary[i,a]=dict(seed=i,arm=a,**counts)
        all_sets.append((people,tasks,summary,flags,refs))
    gates,changes=effects([v[:4]for v in all_sets],seeds)
    return dict(summary=list(summary.values()),gate=gates,changes=changes,**{"choice_"+k:v for k,v in results.items()})


def verify():
    result=total(*(list(rows(k,"intarsia"))for k in RAW))
    for k,t in result.items():assert list(rows(k,"intarsia"))==t,k
    for row in result["gate"]:print("INTARSIA",row)
    return result


if __name__=="__main__":verify()
