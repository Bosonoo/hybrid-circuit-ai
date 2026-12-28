"""BRIDLE. Verify frozen reads, real and shuffled practice, cancellations and costs."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from wicket_counts import (rows,buckets,examine,joined,PAIRS,PICKS,ORDER,LIMITS,SETS,
    c,pin,course,exam,differences,N,B,STEPS,result)

from bridle_cases import ARMS,batches,FIRST,target,RATES
OLD=("bind_paired",)


def check_course(s,i,a,ref,baseline,source):
    assert all(s[k]==ref[k]for k in ("vocabulary","first","start","body","origin","examples",
                       "order","parameters","steps","total","rate","clip","ticks","batch","version"))
    assert all(s[k]==baseline[k]for k in ("order","body","origin","examples","course","tape","vocabulary",
                       "steps","total","rate","clip","ticks","batch","version"))
    assert s["parameters"]==129 and s["previous"]==1042 and s["rate"]==10000
    assert s["start"]==2819421+i and s["replay"]==10
    assert s["paired"]==baseline["last"]and s["origin"]==source["final"]
    assert s["decay"]==round(RATES[a.split("_")[0]]*1000)
    assert s["labels"]==pin(target(i,a.endswith("shuffle")))
    assert s["course"]==pin(course(i,"weave"))and s["order"]==pin(list(batches(i)))
    assert s["first"]!=s["last"]


def total(fits,steps,runs,items):
    data=exam()
    assert len(data)==3096
    receipts=buckets(fits,"seed","arm")
    run=buckets(runs,"seed","arm")
    series=buckets(steps,"seed","arm")
    traces=buckets(items,"seed","arm")
    seeds=sorted(set(v["seed"]for v in fits))
    assert seeds and len(fits)==len(runs)==4*len(seeds)
    assert set(receipts)==set(run)==set(series)==set(traces)
    assert len({v["scripts"]for v in fits})==len({v["scripts"]for v in runs})==1
    frozen=buckets((v for v in rows("items","staystitch") if v["arm"]=="full"),"seed")
    earlier=buckets((v for v in rows("revisions","staystitch")if v["arm"]=="full"),"seed")
    sources={v["seed"]:v for v in rows("fits","staystitch")if v["arm"]=="full"}
    origin=buckets((v for v in rows("items","hasp")if v["arm"]in OLD),"seed")
    panels=[];changes=[];gate=[];groups=[];compare=[];permission=[]
    for i in seeds:
        old=frozen[i,]
        assert len(old)==len(c.deck())
        before={}
        for k in SETS:
            parts=buckets((x for x in old if x["panel"]==k),"group")
            before["standard"if k=="syntax"else k]=[int(all(result(x)for x in v)) for v in parts.values()]
        assert [v["j"]for v in earlier[i,]]==list(range(48))
        for branch,k in (("same","same"),("switch","switch"),("quiet","quiet"),("revised","complete")):
            before[branch]=[v[k]for v in earlier[i,]]
        assert before["revised"]==joined(before,PAIRS["revised"])
        scores={"full":before}
        reference,=receipts[i,"quick_true"]
        controls={v["arm"]:v for v in rows("fits","hasp")if v["seed"]==i}
        previous=buckets((v for v in origin[i,]),"arm")
        for a in (*OLD,*ARMS):
            if a in ARMS:
                s,=receipts[i,a]
                check_course(s,i,a,reference,controls["bind_paired"],sources[i])
                progress=series[i,a]
                assert len(progress)==STEPS and pin(progress)==s["updates"]and progress[-1]["net"]==s["last"]
                train=target(i,a.endswith("shuffle"))
                true=target(i,False)
                for j,(v,draw)in enumerate(zip(progress,batches(i),strict=True),1):
                    assert v["j"]==j and 0<=v["exact"]<=B and 0<=v["correct"]<=B
                    assert v["active"]==sum(true[t]for t in draw)and v["positive"]==sum(train[t]for t in draw)
                    assert 0<=v["enabled"]<=B
                run0,=run[i,a]
                assert run0["final"]==s["final"]and run0["deck"]==pin(data)and 0<=run0["delta"]<=4000
                paths=traces[i,a]
                assert run0["items"]==pin(paths)and run0["tokens"]==sum(x["length"]for x in paths)
                for (p,),g0 in buckets(paths,"panel").items():
                    allowed=[r["admit"]for r in g0]
                    assert all(0<=q<=10**6 for q in allowed)
                    permission.append(dict(seed=i,arm=a,panel=p,n=len(g0),
                        mean=round(sum(allowed)/len(g0)),full=allowed.count(10**6),
                        near_open=sum(q>=950000 for q in allowed),near_closed=sum(q<=50000 for q in allowed)))
            else:paths=previous[a,]
            ok,picked,pan=examine(paths,previous["bind_paired",],data,i,a)
            scores[a]=ok
            panels.extend(pan)
            for j in range(48):
                groups.append(dict(seed=i,arm=a,j=j,**{k:ok[k][j]for k in (*PICKS,"quiet",*PAIRS)},
                        **{"read_"+k:v[j]for k,v in picked.items()}))
            values={k:sum(v)for k,v in ok.items()}
            decline=max(sum(before[k])-values[k]for k in before)
            earlier_ok=all(values[k]>=LIMITS[k]for k in ORDER if k not in PICKS)
            core=all(values[k]>=LIMITS[k]for k in (*PAIRS,"after","delay","cancelled","same","switch","quiet"))
            gate.append(dict(seed=i,arm=a,**values,read_both=sum(picked["both"]),core=int(core),earlier=int(earlier_ok),
                             decline=decline,passed=int(core and earlier_ok and decline<=2)))
            if a in ARMS:
                changes.extend(differences(i,"bind_paired",a,scores["bind_paired"],ok))
                changes.extend(differences(i,"full",a,before,ok))
        for kind in RATES:
            arm=kind+"_true"
            base="bind_paired"
            compare_to=kind+"_shuffle"
            q,r,prev=(scores[k]for k in (arm,compare_to,base))
            changes.extend(differences(i,compare_to,arm,r,q))
            gain=sum(q["quiet"])-sum(prev["quiet"])
            loss=max(sum(prev[k])-sum(q[k])for k in ("both","after","delay","same","switch"))
            mute=min(sum(q["quiet"]),sum(q["cancelled"]))
            effect=sum(q["revised"])-sum(r["revised"])
            choice=sum(q["both"])-sum(r["both"])
            absolute=next(x for x in gate if x["seed"]==i and x["arm"]==arm)["passed"]
            success=(gain>=12 and mute>=46 and loss<=2 and effect>=6 and choice>=6)
            compare.append(dict(seed=i,arm=arm,gain=gain,least=mute,loss=loss,
                revisions=effect,choice=choice,relative=int(success),absolute=absolute,
                passed=int(success and absolute)))
    return dict(gate=gate,panels=panels,changes=changes,groups=groups,compare=compare,permission=permission)


def verify():
    result=total(*(list(rows(k,"bridle"))for k in ("fits","steps","runs","items")))
    assert all(v==list(rows(k,"bridle"))for k,v in result.items())
    for t in result["gate"]:
        print("BRIDLE",*(t[k]for k in "seed arm after original unseen both read_both same switch quiet revised passed".split()))
    return result


if __name__=="__main__":verify()
