"""GUYLINE. Match each changed contact against the unmodified study and the close course."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from guyline_run import ALL,ARMS,TRIALS,CHECKS,VARIANTS,EXTRA,rows,pin
from loom_counts import buckets

COMPARE=dict(plain="initial",hide="plain",anchor="plain",both="plain")
CRITICAL=("back","second","body","example")
ORIGINAL=("old","header","front","first")
STEPS=640
FIELDS=dict(study="internal joint tool read query idle peak first last matched both separate other command later",
            earlier="use hold",general="live whole tool holder place opposite opened kept later opening unexpected",
            purpose="active protect ready reply command internal tool later joint")
RECORD=("study","earlier","general","purpose")


def total(runs,study,earlier,general,purpose):
    assert len(runs)>0 and len(runs)%5==0
    data=dict(study=study,earlier=earlier,general=general,purpose=purpose)
    groups={k:buckets(v,"seed","arm","panel")for k,v in data.items()}
    results={k:[]for k in groups}
    totals={}
    for r in runs:
        i,a=r["seed"],r["arm"]
        totals[i,a]={}
        for k in RECORD:
            t=groups[k]
            tags=[p for u,m,p in t if (u,m)==(i,a)]
            assert len(set(tags))==dict(study=19,earlier=1,general=9,purpose=36)[k]
            assert pin([v for v in data[k]if (v["seed"],v["arm"])==(i,a)])==r[k]
            for p in tags:
                g,base,old=[t[i,w,p]for w in (a,COMPARE.get(a,"initial"),"initial")]
                assert len(g)==len(base)==len(old)==(264 if k=="earlier"else 48)
                match=dict(study="prompt",earlier="line",general="request",purpose="prompt")[k]
                assert [v[match]for v in g]==[v[match]for v in base]==[v[match]for v in old]
                u=dict(seed=i,arm=a,panel=p,n=len(g))
                for q in FIELDS[k].split():
                    u[q]=sum(v[q]for v in g)
                    for label,h in (("",base),("_origin",old)):
                        gain=sum(v[q]>w[q]for v,w in zip(g,h,strict=True))
                        loss=sum(v[q]<w[q]for v,w in zip(g,h,strict=True))
                        assert gain-loss==u[q]-sum(v[q]for v in h)
                        u[q+label+"_gain"]=gain
                        u[q+label+"_loss"]=loss
                if k!="earlier":
                    score=dict(study="internal",general="whole",purpose="joint")[k]
                    u["groups"]=sum(all(y[score]for y in g[j:j+4])for j in range(0,48,4))
                    u["opposites"]=sum(g[j][score]*g[j^1][score]for j in range(0,48,2))
                    u["assignments"]=sum(g[j][score]*g[j^2][score]for j in range(48)if j%4<2)
                if k=="study":
                    u["joined"]=sum(all(y["joint"]for y in g[j:j+4])for j in range(0,48,4))
                results[k].append(u)
                totals[i,a][k,p]=u
    gates=[]
    for r in runs:
        i,a=r["seed"],r["arm"]
        z=totals[i,a]
        def series(key):return [z["study",p][key]for p in CRITICAL]
        v=series("internal")
        gain=sum(series("internal_gain"))-sum(series("internal_loss"))
        adv=min(v[:2]);demo=min(v[2:])
        near=min(z["study",f"gap{n}"]["internal"]for n in range(2,7))
        floor=min(z["study",p]["internal_origin_gain"]-z["study",p]["internal_origin_loss"]for p in ORIGINAL)
        prior=z["earlier","prior"]
        activated=prior["use_origin_gain"]
        held=prior["hold_origin_gain"]
        base=min(z["general",p][k+"_origin_gain"]-z["general",p][k+"_origin_loss"]
                 for p in TRIALS for k in ("live","whole"))
        negative=z["general","quiet"]["opened_origin_gain"]
        new=[z["study",p]for p in EXTRA]
        novel=min(r["internal"]for r in new)
        connected=min(r["joined"]for r in new)
        paired=min(series("joint"))
        improvement=int(adv>=40 and demo>=24 and near>=32 and floor>=-2 and paired>=24)
        generalizes=int(novel>=24 and connected>=6)
        current=totals[i,"plain"]
        minimum=min(z["study",p]["internal"]-current["study",p]["internal"]
                    for p in (*CRITICAL,*(f"gap{n}"for n in range(2,7))))
        value=int(a not in ("initial","plain")and minimum>=-2 and all(
            z["study",p]["joint"]>=min(46,8+current["study",p]["joint"])for p in ("body","example")))
        old=int(base>=-2 and max(activated,held)<=2 and negative==0)
        gates.append(dict(seed=i,arm=a,adverbs=adv,body=demo,nearest=near,extra=gain,original=floor,
          general=base,entered=activated,protect=held,negative=negative,study=improvement,
          preserved=old,worst=novel,groups=connected,paired=paired,low=minimum,
          extends=generalizes,added=value,passed=old*improvement*generalizes*value,complete=sum(z["purpose","form"+p+str(c)]["joint"]
          for p,c in VARIANTS if not c),stop_attempts=sum(z["purpose","form"+p+str(c)]["reply"]
          for p,c in VARIANTS if c)))
    return {**{k+"sums":v for k,v in results.items()},"gates":gates}


def verify():
    d=total(*(list(rows(t,"guyline"))for t in ("runs",*RECORD)))
    for k,v in d.items():assert v==list(rows(k,"guyline")),k
    learned=list(rows("fits","guyline"))
    records=buckets(rows("steps","guyline"),"seed","arm")
    assert len(d["gates"])*4==len(learned)*5
    for r in learned:
        v=records[r["seed"],r["arm"]]
        assert len(v)==STEPS and r["replay"]==10
        assert [w["j"]for w in v]==list(range(1,STEPS+1))
        assert r["model"]==v[-1]["model"]and pin([x["examples"]for x in v])==r["practice"]
        assert sum(w["posted"]for w in v)==5120
        assert all(x["dropped"]>0 and x["eligible"]>0 for x in v)
    for v in d["gates"]:print("GUYLINE",*v.values())


if __name__=="__main__":verify()
