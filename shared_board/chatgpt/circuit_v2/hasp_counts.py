"""HASP. Check paired choices, broken pairings and zero-weight comparisons."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from wicket_counts import (rows,buckets,examine,joined,PAIRS,PICKS,ORDER,LIMITS,SETS,
    c,pin,course,exam,differences,N,B,STEPS,result)

from hasp_cases import ARMS,batches,FIRST
OLD=("weave_bind","weave_sum")


def check_course(s,i,a,ref,baseline,source):
    assert all(s[k]==ref[k]for k in ("vocabulary","first","start","body","origin","examples",
                       "order","parameters","steps","total","rate","clip","ticks","batch","version"))
    assert all(s[k]==baseline[k]for k in ("start","body","origin","examples","course","tape","vocabulary",
                       "first","parameters","steps","total","rate","clip","ticks","batch","version"))
    assert s["parameters"]==1042 and s["rate"]==10000 and s["start"]==2847911+71*i and s["replay"]==10
    assert s["course"]==pin(course(i,"weave"))and s["order"]==pin(list(batches(i)))
    assert s["origin"]==source["final"]and s["body"]==source["last"]
    assert s["steps"]==STEPS and s["total"]==N and s["batch"]==B and s["first"]!=s["last"]


def total(fits,steps,runs,items):
    data=exam()
    assert len(data)==3096
    receipts=buckets(fits,"seed","arm")
    run=buckets(runs,"seed","arm")
    series=buckets(steps,"seed","arm")
    traces=buckets(items,"seed","arm")
    seeds=sorted(set(v["seed"]for v in fits))
    assert seeds and len(fits)==len(runs)==6*len(seeds)
    assert set(receipts)==set(run)==set(series)==set(traces)
    assert len({v["scripts"]for v in fits})==len({v["scripts"]for v in runs})==1
    frozen=buckets((v for v in rows("items","staystitch") if v["arm"]=="full"),"seed")
    earlier=buckets((v for v in rows("revisions","staystitch")if v["arm"]=="full"),"seed")
    sources={v["seed"]:v for v in rows("fits","staystitch")if v["arm"]=="full"}
    origin=buckets((v for v in rows("items","buckle")if v["arm"]in OLD),"seed")
    panels=[];changes=[];gate=[];groups=[];compare=[]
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
        reference,=receipts[i,"sum_base"]
        controls={v["arm"]:v for v in rows("fits","buckle")if v["seed"]==i}
        previous=buckets((v for v in origin[i,]),"arm")
        for a in (*OLD,*ARMS):
            if a in ARMS:
                s,=receipts[i,a]
                check_course(s,i,a,reference,controls["weave_"+a.split("_")[0]],sources[i])
                twin,=receipts[i,a.split("_")[0]+"_base"]
                assert all(s[k]==twin[k]for k in ("tape","observed","course"))
                progress=series[i,a]
                assert len(progress)==STEPS and pin(progress)==s["updates"]and progress[-1]["net"]==s["last"]
                assert all(v["j"]==k+1 and 0<=v["exact"]<=B for k,v in enumerate(progress))
                data0=course(i,"weave")
                for step,draw in zip(progress,batches(i),strict=True):
                    n=sum(t>=FIRST and bool(data0[t][1])for t in draw)//2
                    assert n in (4,5)and step["comparisons"]==n
                    assert step["matched"]==sum(data0[draw[2*k]][1:]==data0[draw[(2*k-1)%(2*n)]][1:][::-1]for k in range(n))
                    cost=0 if a.endswith("_base")else step["rotated"if a.endswith("_unpaired")else"direct"]
                    assert abs(step["loss"]+.25*cost-step["total"])<80
                run0,=run[i,a]
                assert run0["final"]==s["final"]and run0["deck"]==pin(data)and 0<=run0["delta"]<=4000
                paths=traces[i,a]
                assert run0["items"]==pin(paths)and run0["tokens"]==sum(x["length"]for x in paths)
            else:paths=previous[a,]
            ok,picked,pan=examine(paths,previous["weave_bind",],data,i,a)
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
        for kind in ("sum","bind"):
            arm=kind+"_paired"
            base=kind+"_base"
            chosen=scores[arm]
            gains={}
            for side,control in (("base",base),("unpaired",kind+"_unpaired"),("old","weave_"+kind)):
                changes.extend(differences(i,control,arm,scores[control],chosen))
                gains["vs_"+side]=sum(chosen["both"])-sum(scores[control]["both"])
            criterion=next(x for x in gate if x["seed"]==i and x["arm"]==arm)
            loss=max(sum(scores[base][k])-sum(chosen[k])for k in (*ORDER,"same","switch","quiet","revised"))
            extra=sum(chosen["both"])-sum(scores["sum_paired"]["both"])
            altered=series[i,arm]
            compare.append(dict(seed=i,arm=arm,**gains,loss=loss,extra=extra,
                    pairs=sum(r["comparisons"]for r in altered),accidental=sum(r["matched"]for r in altered),
                    relative=int(min(gains["vs_base"],gains["vs_unpaired"])>=6 and loss<=2),
                    interaction=int(extra>=6),absolute=criterion["passed"]))
        changes.extend(differences(i,"sum_paired","bind_paired",scores["sum_paired"],scores["bind_paired"]))
    return dict(gate=gate,panels=panels,changes=changes,groups=groups,compare=compare)


def verify():
    result=total(*(list(rows(k,"hasp"))for k in ("fits","steps","runs","items")))
    assert all(v==list(rows(k,"hasp"))for k,v in result.items())
    for t in result["gate"]:
        print("HASP",*(t[k]for k in "seed arm after original unseen both read_both same switch quiet revised passed".split()))
    return result


if __name__=="__main__":verify()
