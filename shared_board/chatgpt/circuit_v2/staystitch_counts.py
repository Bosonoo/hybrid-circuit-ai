"""STAYSTITCH public recount. Use the previous observer unchanged."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from twinlamp_counts import (BASE,SCALE,SETS,SIZES,GROUPS,N,B,STEPS,POST,OFF,
      deck,curriculum,pin,batches,result,exchanges,rows,buckets)

ARMS=("stable","early","full","shared")


def total(fits,steps,runs,items):
    traces=buckets(items,"seed","arm")
    input_proof=buckets(fits,"seed","arm")
    training=buckets(steps,"seed","arm")
    exams=buckets(runs,"seed","arm")
    seeds=sorted({v["seed"]for v in fits})
    assert seeds and len(fits)==len(runs)==len(seeds)*len(ARMS)
    assert len({v["scripts"]for v in fits})==len({v["scripts"]for v in runs})==1
    assert set(traces)==set(input_proof)==set(training)==set(exams)
    data=deck()
    assert len(data)==1944
    summary=[];changes=[];swaps=[];gate=[]
    for i in seeds:
        scores={}
        first=input_proof[i,"stable"][0]
        old,=[t for t in rows("fits","twinlamp")if t["seed"]==i and t["arm"]=="split"]
        retained={x["panel"]:x for x in rows("summary","twinlamp")if x["seed"]==i and x["arm"]=="split"}
        guides={x["panel"]:x for x in rows("summary","twinlampr")if x["seed"]==i and x["arm"]=="guide"}
        shuffled={x["panel"]:x for x in rows("summary","twinlampr")if x["seed"]==i and x["arm"]=="shuffle"}
        prior=[x for x in rows("items","twinlampr")if x["seed"]==i and x["arm"]=="guide"]
        assert len(prior)==len(data)
        for key in SETS:
            parts=buckets([x for x in prior if x["panel"]==key],"group")
            scores["guide",key]=[int(all(result(v)for v in block))for block in parts.values()]
            assert sum(scores["guide",key])==guides[key]["complete"]
        teach=curriculum(i)
        assert not {v[0]for v in teach}&{v[2]for v in data}
        order=list(batches(i))
        assert len(order)==STEPS and N*8==len(order)*B
        for a in ARMS:
            s,=input_proof[i,a]
            check,=exams[i,a]
            for k in ("first","projection","surface","order","model","lexicon","examples","tokens",
                      "pieces","distinct","alpha","version","steps","parameters","clip","size"):
                assert s[k]==first[k]==old[k]
            assert s["parameters"]==8966 and s["steps"]==STEPS and s["replay"]==10
            assert s["examples"]==pin(teach)and s["order"]==pin(order)
            steps0=training[i,a]
            assert len(steps0)==STEPS and pin(steps0)==s["updates"]and s["last"]==steps0[-1]["net"]
            assert all(v["j"]==k+1 and v["pieces"]>0 for k,v in enumerate(steps0))
            assert sum(t["pieces"]for t in steps0)==8*s["pieces"]
            assert all((t["pieces"],t["yes"])==(q["pieces"],q["yes"])
                       for t,q in zip(steps0,training[i,"stable"],strict=True))
            trace=traces[i,a]
            assert len(trace)==len(data)and pin(trace)==check["items"]and check["deck"]==pin(data)
            assert s["final"]==check["final"] and check["tokens"]==sum(v["length"]for v in trace)
            for j,(v,t)in enumerate(zip(trace,data,strict=True)):
                panel,index,q,label,other=t
                assert (v["index"],v["panel"],v["group"],v["case"])==(j,panel,index,pin(q))
                assert 0<=v["delta"]<=200 and 0<=v["second"]<=v["first"]<=SCALE
                assert 0<=v["strongest"]<=v["mass"]<=v["total"]
                assert all(0<=v[k]<=SCALE for k in ("read0","read1"))
                if not label:assert v["mass"]==v["cosine"]==0 and panel in OFF
                if not other:assert v["other"]==0
                if panel not in POST:assert v["route_total"]==v["fade_total"]==v["joint_total"]==-1
            for key,n,size in zip(SETS,SIZES,GROUPS,strict=True):
                group=[v for v in trace if v["panel"]==key]
                parts=list(buckets(group,"group").values())
                assert len(parts)==n and all(len(t)==size for t in parts)
                scores[a,key]=z=[int(all(result(v)for v in b))for b in parts]
                rate=sum(v["cosine"]for v in group)
                aligned=key in OFF or rate*5>=len(group)*4*SCALE
                if key in POST:swaps.extend(exchanges(i,a,key,parts))
                u=sum(result(v)for g in parts for v in g[::2])if size==4 else 0
                w=sum(result(v)for g in parts for v in g[1::2])if size==4 else 0
                ok=aligned and sum(z)>=BASE[key]and (key not in ("new","recast")or min(u,w)>=72)
                drift=0
                if key in POST:
                    drift=round(sum(abs(x["read0"]-y["read0"])for x,y in
                            zip(group[::2],group[1::2],strict=True))*2/len(group))
                summary.append(dict(seed=i,arm=a,panel=key,n=n,size=size,items=len(group),
                    one=sum(result(v)for v in group),first=u,last=w,complete=sum(z),limit=BASE[key],
                    rival=sum(v["winner"]==2 for v in group),cosine=round(rate/len(group)),ok=int(ok),
                    change=drift,dominant=sum(v["mass"]>v["other"]for v in group),
                    previous=retained[key]["complete"]))
        for a in ARMS:
            current=[v for v in summary if v["seed"]==i and v["arm"]==a]
            counts={k:sum(scores[a,k])for k in SETS}
            losses=max(sum(scores["guide",k])-counts[k]for k in SETS)
            gain=min(counts[k]-retained[k]["complete"]for k in POST)
            edge=min(counts[k]-shuffled[k]["complete"]for k in POST)
            local=int(min(gain,edge)>=24 and all(counts[k]>=BASE[k]for k in (*POST,"cancelled")))
            advance=int(local and all(v["ok"] for v in current if v["panel"]not in POST))
            swap=[v for v in swaps if v["seed"]==i and v["arm"]==a and v["part"]=="route"]
            assert len(swap)==3
            mechanism=int(all(v["passed"]for v in swap))
            gate.append(dict(seed=i,arm=a,**counts,minimum_gain=gain,shuffle=edge,local=local,advances=advance,
                  mechanism=mechanism,vs_guide=losses,local_close=int(advance and losses<=2)))
            for key in SETS:
                one,two=scores["guide",key],scores[a,key]
                changes.append(dict(seed=i,arm=a,control="guide",panel=key,n=len(one),
                       guide=sum(one),other=sum(two),up=sum(x<y for x,y in zip(one,two)),
                       down=sum(x>y for x,y in zip(one,two))))
    return dict(summary=summary,changes=changes,gate=gate,swaps=swaps)


def verify():
    results=total(*(list(rows(k,"staystitch"))for k in ("fits","steps","runs","items")))
    assert all(v==list(rows(k,"staystitch"))for k,v in results.items())
    for v in results["gate"]:print("STAYSTITCH",*v.values())
    return results


if __name__=="__main__":verify()
