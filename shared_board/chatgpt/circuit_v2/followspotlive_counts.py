"""Autonomous FOLLOWSPOTLIVE evaluation, from numerical observations and hashes."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from keystone_counts import PIN,rows,buckets,pin,deck,KEYS,pair
import promptbook_counts as test

ARMS=("uniform","select")
RAW=("writers","answers","runs","items")


def alike(v,w):
    return all(v[k]==w[k]for k in v if k not in ("arm","parity"))


def total(writers,answers,runs,items):
    assert pin(deck())==PIN
    log=buckets(writers,"seed","arm")
    old={k:buckets([q for q in rows(k,"overture")if q["arm"]=="contrast"],"seed")
         for k in ("answers","items","writers")}
    compare={r["seed"]:r["exam"]for r in rows("runs","followspot")}
    data=buckets(answers,"seed","arm")
    goals=buckets(items,"seed","arm")
    seeds=sorted({i for i,a in log})
    assert seeds and set(log)==set(data)==set(goals)and len(ARMS)*len(seeds)==len(log)==len(writers)
    summary=[]
    for run in runs:
        key=i,a=run["seed"],run["arm"]
        w,=log[key]
        p,=old["writers"][i,]
        assert w["model"]==run["model"]and w["exam"]==run["exam"]
        assert w["n"]==52721688 and w["inherited"]==p["model"]and w["control"]==p["exam"]
        assert w["deck"]==PIN and w["comparison"]==compare[i]and w["arm_code"]==ARMS.index(a)
        live=data[key]
        assert pin(live)==w["items"]and [v["j"]for v in live]==list(range(48))
        if a=="uniform":
            assert all(alike(x,y)for x,y in zip(live,old["answers"][i,],strict=True))
            assert all(alike(x,y)for x,y in zip(goals[key],old["items"][i,],strict=True))
        values={k:sum(v[k]for v in live)for k in KEYS}
        for k in ("prior","fields","story","complete"):
            values[k+"_pairs"]=sum(pair([v[k]for v in live]))
        summary.append(dict(seed=i,arm=a,**values))
    groups=test.total(runs,items)
    a={(x["seed"],x["arm"]):x for x in summary}
    b={(x["seed"],x["arm"],x["group"]):x for x in groups["summary"]}
    gates=[]
    changes=[]
    for i in seeds:
        before,after=(log[i,u][0]for u in ARMS)
        assert all(before[k]==after[k]for k in ("model","filter","inherited","comparison"))
        shown=next(q for q in groups["decision"]if q["seed"]==i and q["arm"]=="select")
        retention={k:a[i,"select"][k]-a[i,"uniform"][k]for k in ("prior","chat","complete")}
        fresh,usual=(b[i,"select",k]["strict"]-b[i,"uniform",k]["strict"]for k in ("fresh","cue"))
        def increment(metric):
            return b[i,"select","change"][metric]-b[i,"uniform","change"][metric]
        def hazards(pairset,columns):
            return sum(any(y[k]>x[k]for k in columns)for x,y in zip(pairset[i,"uniform"],pairset[i,"select"],strict=True))
        risk=hazards(data,("raw","excess","bad","goal_bad"))
        risk+=sum(y["goal_open"]<x["goal_open"]for x,y in zip(data[i,"uniform"],data[i,"select"],strict=True))
        risk+=hazards(goals,("blocked","story_bad","next_bad","open_bad"))
        risk+=sum(y["ready"]<x["ready"]for x,y in zip(goals[i,"uniform"],goals[i,"select"],strict=True))
        changes_now=b[i,"select","change"]
        gain=increment("problem_groups")
        complete=increment("whole_groups")
        eligible=int(gain>=6 and complete>=3 and min(fresh,usual,*retention.values())>=-2 and
                 risk==0 and shown["withdraw"]==0)
        gates.append(dict(seed=i,need=changes_now["problem_groups"],gain=gain,whole=changes_now["whole_groups"],
              net=complete,ordinary=usual,fresh=fresh,**retention,risk=risk,withdraw=shown["withdraw"],
              admits=eligible,absolute=shown["passes"]))
        for group in test.MODES:
            p,q=([v for v in goals[i,m]if v["group"]==group]for m in ARMS)
            for col in ("problem","effect","strict","whole","later","facts"):
                for both in (0,1):
                    def project(seq):
                        if not both:return [x[col]for x in seq]
                        return [int(all(z[col]for z in v))for v in buckets(seq,"j").values()]
                    x,y=map(project,(p,q))
                    assert len(x)==len(y)
                    changes.append(dict(seed=i,group=group,metric=col,by_account=both,n=len(x),
                       uniform=sum(x),select=sum(y),repairs=sum(v>u for u,v in zip(x,y)),
                       spoils=sum(v<u for u,v in zip(x,y))))
    return dict(summary=summary,gate=gates,changes=changes,**{"choice_"+k:v for k,v in groups.items()})


def verify():
    result=total(*(list(rows(k,"followspotlive"))for k in RAW))
    for name,seq in result.items():assert seq==list(rows(name,"followspotlive")),name
    for row in result["gate"]:print("FOLLOWSPOTLIVE",row)
    return result


if __name__=="__main__":verify()
