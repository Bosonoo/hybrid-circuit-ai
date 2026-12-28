"""WICKET. Matched vocabulary, independent word pairings. Re-score every group."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from wicket_cases import ARMS,course,pin,c,exam
from pivot_counts import (SHAPE,LIMITS,PAIRS,PICKS,ORDER,SCALE,strict,selected,
                        GROUPS,rows,buckets,joined,N,B,STEPS,batches,SETS,result)


def differences(i,a,b,left,right):
    for k,x in left.items():
        y=right[k]
        yield dict(seed=i,control=a,arm=b,panel=k,n=len(x),old=sum(x),new=sum(y),
                 repaired=sum(u<v for u,v in zip(x,y,strict=True)),spoiled=sum(u>v for u,v in zip(x,y,strict=True)))


def check_course(s,i,a,ref,baseline,source):
    assert all(s[k]==ref[k]for k in ("vocabulary","first","start","body","origin","examples",
                       "order","parameters","steps","total","rate","clip","ticks","batch","version"))
    assert all(s[k]==baseline[k]for k in ("first","start","body","origin","examples",
                       "order","parameters","steps","total","rate","clip","ticks","batch","version"))
    assert s["parameters"]==1122 and s["rate"]==10000 and s["start"]==2847911+71*i and s["replay"]==10
    assert s["course"]==pin(course(i,a.split("_")[0]))and s["order"]==pin(list(batches(i)))
    assert s["origin"]==source["final"]and s["body"]==source["last"]
    assert s["steps"]==STEPS and s["total"]==N and s["batch"]==B and s["first"]!=s["last"]


def examine(trace,reference,data,i,a):
    for j,(v,t,u)in enumerate(zip(trace,data,reference,strict=True)):
        assert (v["index"],v["panel"],v["group"],v["case"])==(j,t[0],t[1],pin(t[2]))
        assert 0<=v["second"]<=v["first"]<=SCALE and 0<=v["strongest"]<=v["mass"]<=v["total"]
        assert 0<=v["read0"]<=SCALE and 0<=v["read1"]<=SCALE and v["delta"]<=200
        assert all(v[k]==u[k]for k in ("length","case","write","hold","memory"))
    ok={}
    picked={}
    panels=[]
    for k,(n,size)in SHAPE.items():
        sub=[v for v in trace if v["panel"]==k]
        parts=list(buckets(sub,"group").values())
        assert len(parts)==n and all(len(v)==size for v in parts)
        if k in (*PICKS,"quiet"):assert [v[0]["group"]for v in parts]==list(range(n))
        ok[k]=[int(all(strict(v)for v in block))for block in parts]
        if k in PICKS:picked[k]=[int(all(selected(v,data[v["index"]])for v in block))for block in parts]
        panels.append(dict(seed=i,arm=a,panel=k,n=n,size=size,items=len(sub),
            read_groups=sum(picked[k])if k in PICKS else -1,
            read=sum(selected(v,data[v["index"]])for v in sub)if k in PICKS else -1,
            correct=sum(strict(v)for v in sub),complete=sum(ok[k]),
            right=sum(v["winner"]==1 for v in sub),other=sum(v["winner"]==2 for v in sub)))
    for k,combo in PAIRS.items():
        ok[k]=joined(ok,combo)
        if k!="revised":picked[k]=joined(picked,combo)
    return ok,picked,panels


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
    origin=buckets((v for v in rows("items","pivot")if v["arm"].startswith("cross_")),"seed")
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
        reference,=receipts[i,"deal_line"]
        controls={v["arm"]:v for v in rows("fits","pivot")if v["seed"]==i}
        previous=buckets((v for v in origin[i,]),"arm")
        for a in ("cross_line","cross_mix",*ARMS):
            if a in ARMS:
                s,=receipts[i,a]
                check_course(s,i,a,reference,controls["cross_mix"],sources[i])
                twin,=receipts[i,a.split("_")[0]+"_line"]
                assert all(s[k]==twin[k]for k in ("tape","observed","course"))
                progress=series[i,a]
                assert len(progress)==STEPS and pin(progress)==s["updates"]and progress[-1]["net"]==s["last"]
                assert all(v["j"]==k+1 and 0<=v["exact"]<=B for k,v in enumerate(progress))
                run0,=run[i,a]
                assert run0["final"]==s["final"]and run0["deck"]==pin(data)and 0<=run0["delta"]<=2000
                paths=traces[i,a]
                assert run0["items"]==pin(paths)and run0["tokens"]==sum(x["length"]for x in paths)
            else:paths=previous[a,]
            ok,picked,pan=examine(paths,previous["cross_mix",],data,i,a)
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
        for a,b in (("cross_line","deal_line"),("cross_mix","deal_mix"),("cross_mix","weave_mix"),
                    ("deal_line","weave_line"),("deal_mix","weave_mix"),("deal_line","deal_mix"),("weave_line","weave_mix")):
            changes.extend(differences(i,a,b,scores[a],scores[b]))
        def gain(new,old):return sum(scores[new]["both"])-sum(scores[old]["both"])
        wide=gain("weave_mix","deal_mix")
        old=gain("weave_mix","cross_mix")
        mix=gain("weave_mix","weave_line")
        worst=max(sum(scores["deal_mix"][k])-sum(scores["weave_mix"][k])for k in (*ORDER,"quiet","revised"))
        compare.append(dict(seed=i,wide=wide,baseline=old,nonlinear=mix,worst=worst,
            teaching=int(min(wide,old)>=6 and worst<=2),mixing=int(mix>=6),absolute=gate[-1]["passed"]))
    return dict(gate=gate,panels=panels,changes=changes,groups=groups,compare=compare)


def verify():
    result=total(*(list(rows(k,"wicket"))for k in ("fits","steps","runs","items")))
    assert all(v==list(rows(k,"wicket"))for k,v in result.items())
    for t in result["gate"]:
        print("WICKET",*(t[k]for k in "seed arm after original unseen both read_both same switch quiet revised passed".split()))
    return result


if __name__=="__main__":verify()
