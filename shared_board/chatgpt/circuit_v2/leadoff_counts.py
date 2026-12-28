"""LEADOFF. Recount free outcomes in the four matched conditions and retain losses."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from keystone_counts import PIN,rows,buckets,pin,deck,KEYS,pair,delta
from leadoff_cases import ARMS,DEPTH,STEPS
import promptbook_counts as test
STUDY="leadoff"
DOSES=((731749,1104896,250828,53167),(733724,1104640,250959,53100),(732693,1101568,251411,53314))
PINS=(
    ("0ad6e5dc6e363e441a0eb16843a2b6d4f515c9ad659827f4cb295bf5731caf1e",
     "cafbdc531a432b2ed984af8af90bac1971d3d8bf4bd7ec63d66ad6939210e10f"),
    ("cb06a11a131c5f4ac00e3df76f9d9749a49a8cf20ed210c1e092a0511a5f077b",
     "58c34dfb1aa56246b4653e4d8a6c64ede0359dc31af90f347aa706019fe60ace"),
    ("bf5c456b35e7631d10c0fc92b10e1275e6f5ba018ba0f779f5ce5aba484d1171",
     "f83aed035d57e46856c0b132e916462a3a9240afa260a8ab548cec91e8082be3"),
)
ORDERS=("contrast_cut","contrast","lead_cut","lead")


def training(fits,steps):
    old={r["seed"]:r for r in rows("fits","overture")if r["arm"]=="contrast"}
    data=buckets(steps,"seed","arm")
    assert fits and len(fits)==len(data)
    checked={}
    for r in fits:
        i=r["seed"]
        assert i in (1,2,3)and r["arm"]=="lead"and r["layer"]==12
        assert r["total"]==52713110 and r["adjust"]==4734929 and r["replay"]==10
        x=data[i,"lead"]
        assert r["series"]==pin(x)and [u["j"]for u in x]==list(range(1,STEPS+1))
        assert [u["j"]for u in x if u["probe"]]==[1,100,110,320,640]
        assert all(u["ticks"]%256==0 and u["live"]<=u["ticks"]and u["return_grad"]>0 for u in x)
        assert all(u["choices"]==1+u["j"]%2 and 0<=u["wired"]<=u["choices"]for u in x)
        assert all(abs(u["original"]+.125*(u["emphasis"]+u["contrast"])-u["loss"])<=4 for u in x)
        assert all(r[k]==old[i][k]for k in ("start","prior","fixed","alpha","total","adjust","anchor"))
        assert r["contrast"]==old[i]["model"]and r["material"]==pin(PINS[i-1])
        assert (r["course"],r["positions"])==PINS[i-1]and pin([v["indexes"]for v in x])==r["positions"]
        assert tuple(sum(v[k]for v in x)for k in ("live","ticks","pieces","marked"))==DOSES[i-1]
        assert r["forecast"]<=3600 and r["peak"]<6.5*2**30
        checked[i,"lead"]=r
    return checked


def total(fits,steps,writers,answers,exams,items):
    paired=training(fits,steps)
    assert pin(deck())==PIN
    runs=buckets(writers,"seed","arm")
    tests=buckets(answers,"seed","arm")
    assert len(runs)==len(tests)==len(writers)
    tables=[]
    for (i,a),single in runs.items():
        r,=single
        fit=paired[i,a.removesuffix("_cut")]
        assert r["base"]==fit["anchor"]
        assert r["n"]==52713110 and r["deck"]==PIN and r["learned"]==fit["model"] and r["last"]==fit["final"]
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
    decisions=buckets(value["decision"],"seed","arm")
    stages=buckets([*items,*(q for q in rows("items","overture")if q["arm"]in ORDERS)],"seed","arm")
    old_items=buckets((q for q in rows("answers","overture")if q["arm"]in ORDERS),"seed","arm")
    tests.update(old_items)
    changes=[];scores=[];gates=[]
    for i,_ in sorted(paired):
        assert runs[i,"lead"][0]["model"]==runs[i,"lead_cut"][0]["model"]
        first=tests[i,"contrast"]
        profile=stages[i,"contrast"]
        assert len(first)==48 and len(profile)==216
        def for_group(a,k):return [q for q in stages[i,a]if q["group"]==k]
        def joined(z,key):return [int(all(t[key]for t in g))for g in buckets(z,"j").values()]
        measures={}
        for a in ORDERS:
            people=tests[i,a]
            cases=stages[i,a]
            assert [(v["ask"],v["wanted"])for v in people]==[(v["ask"],v["wanted"])for v in first]
            assert [(v["cue"],v["j"],v["branch"])for v in cases]==[(v["cue"],v["j"],v["branch"])for v in profile]
            d={}
            for group in test.MODES:
                data=for_group(a,group)
                for k in ("problem","action","effect","strict","whole","facts"):
                    d[group+"_"+k]=sum(v[k]for v in data)
                    d[group+"_"+k+"_groups"]=sum(joined(data,k))
            d.update({k:sum(q[k]for q in people)for k in ("prior","chat","complete","story","goal","fields")})
            d["added"]=sum(any(v[q]>o[q]for q in ("excess","raw","bad","goal_bad","fault"))or
                 any(v[q]<o[q]for q in ("opened","withdraw","goal_open"))for o,v in zip(first,people,strict=True))
            d["added"]+=sum(any(v[q]>o[q]for q in ("open_bad","story_bad","next_bad","blocked"))or
                 v["ready"]<o["ready"]or v["group"]=="withdraw"and v["silent"]<o["silent"]
                 for o,v in zip(profile,cases,strict=True))
            measures[a]=d
            scores.append(dict(seed=i,arm=a,**d))
        for a,b in (("lead","contrast"),("lead","lead_cut"),("contrast","contrast_cut")):
            for k in ("prior","chat","complete","story","fields","goal","withdraw","raw","bad","goal_bad"):
                x,y=([int(bool(v[k]))for v in tests[i,m]]for m in (b,a))
                changes.append(delta(i,"earlier",b,a,k,x,y))
            for group in test.MODES:
                x,y=(for_group(m,group)for m in (b,a))
                for k in ("problem","action","effect","strict","whole","facts","later","silent"):
                    changes.append(delta(i,group,b,a,k,[v[k]for v in x],[v[k]for v in y]))
                    changes.append(delta(i,group,b,a,k+"_groups",joined(x,k),joined(y,k)))
        u,v,w,z=[measures[k]for k in ORDERS]
        def diff(k):return z[k]-v[k]
        need=diff("change_problem_groups")
        both=diff("change_whole_groups")
        groups=diff("cue_whole_groups")+diff("fresh_whole_groups")
        minimum=min(diff(k)for k in ("cue_strict","fresh_strict","prior","chat","complete","story","goal"))
        cut=z["change_whole_groups"]-w["change_whole_groups"]
        gain=cut-v["change_whole_groups"]+u["change_whole_groups"]
        judge,=decisions[i,"lead"]
        assert judge["complete_change"]==z["change_whole_groups"]
        risk=z["added"]
        positive=int(need>=6 and both>=3 and groups>=3 and minimum>=-2 and not risk and not judge["withdraw"])
        mechanism=int(cut>=2 and gain>=2)
        absolute=int(judge["passes"]and all(not any(q[k]for k in ("raw","excess","bad","goal_bad","fault"))and
                                        q["goal_open"]for q in tests[i,"lead"]))
        gates.append(dict(seed=i,need=need,both=both,other=groups,lowest=minimum,risk=risk,
                   withdrawal=judge["withdraw"],cut=cut,interaction=gain,improved=positive,
                   specific=mechanism,absolute=absolute,passed=int(positive and mechanism and absolute)))
    export.update(totals=scores,changes=changes,gates=gates)
    return export


def verify():
    data=[list(rows(k,STUDY))for k in ("fits","steps","writers","answers","runs","items")]
    result=total(*data)
    for k,v in result.items():assert v==list(rows(k,STUDY)),k
    print("LEADOFF",len(data[0]),"fits",len(data[1]),"steps",len(data[-1]),"branches")
    for r in result.get("gates",[]):print(r)


if __name__=="__main__":verify()
