"""LECTERN. Reconstruct each original decision and the feasible joint threshold intervals."""
from pathlib import Path
from statistics import median_low
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from vocative_counts import old,deck,rows,buckets,score,pin,recover,STATES,RAW
from livery_counts import masks
from counterpoise import AXES,trial,profile
ARMS=("middle","middlefree","middleboth","middlelive","middlereverse")


def source(a):
    assert a in ARMS
    return "middlefree"


def margins(block):
    population=[]
    raw=[]
    for row in block:
        data=[[[row[f"{j}_{n}_{k}"]for k in range(3)]for n in range(24)]for j in range(4)]
        assert pin(data)==row["readout"]and all(row[k]==v for k,v in masks(data).items())
        for quad in zip(*data,strict=True):
            values={u+"_"+k:t for u,z in zip(AXES,quad,strict=True)
                    for k,t in zip(("decision","gap","lead"),z,strict=True)}
            population.append(trial(values))
            raw.extend(abs(quad[j][2]+quad[j+1][2]) for j in (0,2))
    report=profile(population)
    assert all(report[k]==score(block)[k]for k in ("eligible","both","specific","backwards"))
    bar=max(q["lo"]for q in population)
    best=sum(q["hi"]>bar for q in population)
    assert 0<=best<=report["max_joint"]
    return dict(ceiling=report["max_joint"],safe_ceiling=best,at_zero=report["zero"],
                narrow=report["small"],abs_sum=median_low(raw),width=report["med_width"])


def phrases(i,block):
    marks=deck.manifest()
    by=buckets(block,"arm","frame","separator")
    assert len(block)==len(deck.KEYS)*len(ARMS)
    result=[]
    for arm in ARMS:
        sample=[v for v in block if v["arm"]==arm]
        assert [(v["frame"],v["separator"],v["pair"])for v in sample]==list(deck.KEYS)
        assert [v["messages"]for v in sample]==marks
        for frame in deck.FRAMES:
            for sep in deck.SEPS:
                sel=by[arm,frame,sep]
                assert len(sel)==6
                result.append(dict(seed=i,arm=arm,frame=frame,separator=sep,
                          **score(sel),**margins(sel),**recover(by[source(arm),frame,sep],sel)))
    return result


def assess(i,z):
    course=old.manifest(i)
    practice=buckets(z["practice"],"step","arm")
    cases=buckets(z["items"],"step","arm","scenario")
    assert len(z["practice"])==len(STATES)*len(ARMS)*1024
    assert len(z["items"])==len(STATES)*len(ARMS)*12
    for panel in old.CROSS[1:]:
        assert len(course[panel])==72
    table=[];gates=[];test=phrases(i,z["phrases"])
    for step in STATES:
        for arm in ARMS:
            p=practice[step,arm]
            assert [q["messages"]for q in p]==[r["messages"]for r in course["practice"]]
            assert [q["j"]for q in p]==list(range(1024))
            assert all(0<=x[v]<4 for x in p for v in ("a","b","c","d"))
            learned=sum([r[k]for k in ("a","b","c","d")]==[0,1,0,1]for r in p)
            for panel in old.CROSS[1:]:
                sample=cases[step,arm,panel]
                assert [x["family"]for x in sample]==list(old.STYLES)
                for row in sample:
                    assert row["messages"]==pin([x["messages"]for x in course[panel]if x["family"]==row["family"]])
                for j,name in enumerate((*old.STYLES,"all")):
                    s=slice(j,j+1)if name!="all"else slice(None)
                    result=score(sample[s])
                    change=recover(cases[step,source(arm),panel][s],sample[s])
                    table.append(dict(seed=i,arm=arm,step=step,practice=learned,scenario=panel,
                                      family=name,**result,**change,**margins(sample[s])))
        held={(r["arm"],r["family"]):r for r in table if r["step"]==step and r["scenario"]=="held"}
        assert len(held)==4*len(ARMS)
        for arm in ARMS:
            ref=source(arm)
            s=held[arm,"all"]
            u=held[arm,"choice"]
            delta=u["specific"]-held[ref,"choice"]["specific"]
            lost=s["specific_loss"]
            decision=int(u["specific"]>=20 and s["specific"]>=68 and lost<=2 and not s["failed_stop"])
            extra=[r for r in test if r["arm"]==arm]
            kept=[r["specific"]for r in extra if r["separator"]=="period"and r["frame"]in ("keep","retain")]
            assert len(kept)==2
            low=min(kept)if step==4096 else -1
            new=sum(r["failed_stop"]for r in extra)if step==4096 else -1
            def challenge(a):
                return sum(r["specific"]for r in test if r["arm"]==a and r["separator"]=="period"
                           and r["frame"]in ("keep","retain"))
            gains=[challenge(arm)-challenge(a)if step==4096 else -999 for a in ARMS if a not in ("middle","middlelive")]
            supports=int(arm=="middlelive"and decision and low>=72 and min(gains)>=24)
            eligible=int(supports and not new and not s["new_stop_error"])
            gates.append(dict(seed=i,step=step,arm=arm,practice=s["practice"],held=s["specific"],
                 gain=delta,choice=u["specific"],ordering=u["both"],lost=lost,failed=s["failed_stop"],
                 introduced=s["new_stop_error"],tested=decision,minimum=low,more_failed=new,
                 vs_free=gains[0],vs_both=gains[1],vs_reverse=gains[2],supports=supports,eligible=eligible))
    return table,gates,test


def total(inputs):
    result={k:[]for k in ("summary","gates","ranking")}
    index={k:buckets(inputs[k],"seed")for k in RAW[1:]}
    seeds=[r["seed"]for r in inputs["runs"]]
    assert seeds and len(set(seeds))==len(seeds)and all(set(d)=={(i,)for i in seeds}for d in index.values())
    for row in inputs["runs"]:
        i=row["seed"]
        z={k:v[i,]for k,v in index.items()}
        for k,values in z.items():assert pin(values)==row[k],k
        assert row["deck"]==pin(old.manifest(i))and row["extra"]==pin(deck.manifest())
        assert row["batches"]==256 and row["queries"]==13824 and row["maxerror"]<=2000000
        assert [u["arm"]for u in z["fits"]]==list(ARMS)
        assert len({u["origin"]for u in z["fits"]})==1
        steps=buckets(z["steps"],"arm")
        for r in z["fits"]:
            curve=steps[r["arm"],]
            assert r["n"]==7047 and r["replay"]==10 and r["updates"]==4096
            assert len(curve)==32 and [x["step"]for x in curve]==list(range(128,4097,128))
            assert all(0<=x["correct"]<=4096 and 0<=x["groups"]<=1024 for x in curve)
            assert curve[7]["model"]==r["first"]and curve[-1]["model"]==r["last"]
            assert sum(v["words"]for v in curve)==r["words"]
        assert len({pin([x["exposure"]for x in curve])for curve in steps.values()})==1
        for k,group in zip(result,assess(i,z),strict=True):result[k].extend(group)
    return result


def verify():
    tally=total({k:list(rows(k,"lectern"))for k in RAW})
    for k,q in tally.items():assert list(rows(k,"lectern"))==q,k
    for v in tally["gates"]:print("LECTERN",*v.values())


if __name__=="__main__":verify()
