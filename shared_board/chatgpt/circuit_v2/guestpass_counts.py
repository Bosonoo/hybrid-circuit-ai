"""GUESTPASS. Recount unassisted internal decisions without torch or model files."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from guestpass_cases import SETS,ALL,PROBES,ARMS,STEPS,RATE,BATCH,pin,deck,case,TWINS,ABSENT
from loom_counts import rows,buckets
NAMES=("pre","asked","continued","story","cancellation","new","chat","direct","talk",
       "exchange","later","withdraw","fresh","hello","again","greeting")
TABLES=("runs","steps","fits","items")


def right(q):
    return all(q[k]==int(q["panel"]in ABSENT)for k in ("asked","continued","story"))


def changed(q):return bool(q["new"]or q["direct"])


def total(runs,steps,fits,items):
    sources=buckets(runs,"seed")
    trace=buckets(steps,"seed","arm")
    models=buckets(fits,"seed","arm")
    groups=buckets(items,"seed","arm","dataset","panel")
    records=buckets(items,"seed")
    assert len(runs)==len(sources)==3 and len(fits)==len(trace)==len(models)==6
    assert len({r["scripts"]for r in runs})==len({r["code"]for r in fits})==1
    summary=[]
    decisions=[]
    gates=[]
    for i in (1,2,3):
        r,=sources[i,]
        assert r["deck"]==pin(deck())and r["items"]==pin(records[i,])
        assert len(records[i,])==len(deck())*len(PROBES)
        for a in ARMS:
            f,=models[i,a]
            origin,=models[i,"now"]
            log=trace[i,a]
            assert f["initial"]==origin["initial"]and f["course"]==origin["course"]
            assert f["size"]==805 and f["replay"]==10 and f["rate"]==10000 and f["source"]==r["source"]
            assert len(log)==STEPS and r[a]==f["model"]==log[-1]["model"]!=f["initial"]
            assert pin(log)==f["trace"]and f["size"]==805 and BATCH==32 and RATE==.01
            for j,(w,v)in enumerate(zip(log,trace[i,"now"],strict=True)):
                assert w["step"]==j+1 and w["batch"]==v["batch"]
                assert 0<=w["found"]<=48 and 0<=w["extra"]<=144 and w["loss"]>0
                if j==0 or a=="now":assert w["feedback"]==0
            if a=="carry":assert log[1]["feedback"]>0
        for a in PROBES:
            family=[]
            for d in SETS:
                tests={p:groups[i,a,d,p]for p in ALL}
                for p,group in tests.items():
                    assert len(group)==48
                    for j,z in enumerate(group):
                        raw=case(d,p,j)
                        assert z["base"]==raw["key"]and z["case"]==pin(raw)and z["j"]==j
                        assert z["inputs"]==groups[i,"off",d,p][j]["inputs"]
                        for k in NAMES:
                            assert z[k]in (0,1)and 0<=z["a_"+k]<=1000000
                            assert z["a_"+k]==500000 or z[k]==int(z["a_"+k]>500000)
                            if a=="off":assert z["a_"+k]==0
                        if a not in ("carry","fixed")or p in ("ordinary","wording","distance"):
                            for m,n in zip(NAMES[2:9],NAMES[9:],strict=True):
                                assert z["a_"+m]==z["a_"+n]
                    counts={k:sum(z[k]for z in group)for k in NAMES}
                    summary.append(dict(seed=i,arm=a,dataset=d,panel=p,ok=sum(map(right,group)),
                        switch=sum(map(changed,group)),**counts))
                scores={p:sum(map(right,test))for p,test in tests.items()}
                clean=live=transfer=mistaken=0
                for j in range(48):
                    bunch=[tests[p][j]for pair in TWINS for p in pair]
                    clean+=all(right(z)and not changed(z)for z in bunch)
                    for v in bunch:
                        if right(v):
                            target=int(v["panel"]not in ABSENT)
                            live+=1
                            transfer+=v["exchange"]==target
                            mistaken+=v["again"]
                switches=max(sum(map(changed,x))for x in tests.values())
                alarms=max(sum(bool(z["chat"]or z["talk"])for z in x)for x in tests.values())
                ok=min(scores[p]for p in ("ordinary","meaning","distance","unknown"))>=46
                passed=ok and scores["wording"]>=44 and clean>=42 and switches<=2 and alarms<=2
                candidate=scores["unknown"]>=36 and scores["meaning"]>=44
                row=dict(seed=i,arm=a,dataset=d,**scores,fours=clean,switch=switches,
                         alarm=alarms,opportunities=live,transfer=transfer,misdirect=mistaken,
                         passes=int(passed),entry=int(candidate))
                family.append(row)
                decisions.append(row)
            gates.append(dict(seed=i,arm=a,**{k:sum(x[k]for x in family)for k in
                (*ALL,"fours","opportunities","transfer","misdirect")},
                worst=min(x["unknown"]for x in family),excess=max(48-x["meaning"]for x in family),
                switches=max(x["switch"]for x in family),alarm=max(x["alarm"]for x in family),
                passes=min(x["passes"]for x in family),entry=min(x["entry"]for x in family)))
        results={v["arm"]:v for v in gates if v["seed"]==i}
        for a,k in results.items():
            k["gain"]=k["unknown"]-results["now"]["unknown"]
            k["effect"]=k["unknown"]-results["cut"]["unknown"]
            k["evidence"]=int(a=="carry"and k["passes"]and k["gain"]>=8 and k["effect"]>=8
                    and 2*k["transfer"]>=k["opportunities"]>0)
    return dict(summary=summary,decisions=decisions,gates=gates)


def verify():
    expected=total(*(list(rows(k,"guestpass"))for k in TABLES))
    for k,v in expected.items():assert v==list(rows(k,"guestpass")),k
    for v in expected["gates"]:print("GUESTPASS",v["seed"],v["arm"],v["unknown"],v["meaning"],v["entry"])
    return expected


if __name__=="__main__":verify()
