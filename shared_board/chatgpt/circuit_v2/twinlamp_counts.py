"""Recount frozen TWINLAMP groups from public traces without tensors or a teacher."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from twinlamp_cases import (SETS,SIZES,GROUPS,ARMS,N,B,STEPS,POST,OFF,
                            deck,curriculum,pin,batches)
from loom_counts import rows,buckets
from spotlightr_counts import BASE as FIRST,SCALE

BASE=dict(FIRST,after=36,syntax=30,delay=24,cancelled=46)


def result(x,transfer="",recipient=False):
    if x["panel"]in OFF:
        assert not transfer
        return int(5*x["first"]<=SCALE)
    p=transfer+"_"if transfer else""
    prefix=p+("old_"if transfer and recipient else"")
    winner=1 if recipient or not transfer else 2
    return int(x[p+"winner"]==winner and x[p+"first"]>x[p+"second"]
        and 2*x[prefix+"mass"]>x[p+"total"]and 2*x[prefix+"strongest"]>=SCALE)


def exchanges(seed,arm,name,block):
    matched=[]
    for pair in block:
        assert len(pair)==4
        for q in (pair[:2],pair[2:]):
            left,right=q
            assert left["group"]==right["group"]
            for u,v in (q,q[::-1]):
                for k in ("total","first","second","strongest","mass"):
                    assert u["joint_"+k]==v[k]
                assert result(u,"joint")==result(v)
            if arm=="joint":assert sum(result(t)for t in q)<=1
            matched.append(q)
    assert len(matched)==96
    allrows=[v for g in matched for v in g]
    eligible=[g for g in matched if all(result(t)for t in g)]
    for key in ("route","fade","joint"):
        before=[result(t)for t in allrows]
        after=[result(t,key,True)for t in allrows]
        donor=[result(t,key)for t in allrows]
        assert not any(a and b for a,b in zip(after,donor))
        switched=sum(all(result(t,key) for t in g)for g in eligible)
        if key=="joint":assert switched==len(eligible)
        yield dict(seed=seed,arm=arm,panel=name,part=key,pairs=len(matched),eligible=len(eligible),
            followed=switched,passed=int(len(eligible)>=24 and switched*10>=9*len(eligible)),
            original=sum(before),still=sum(after),donor=sum(donor),neither=len(before)-sum(donor)-sum(after),
            added=sum(u>v for u,v in zip(after,before)),lost=sum(u<v for u,v in zip(after,before)))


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
        first=input_proof[i,"joint"][0]
        teach=curriculum(i)
        assert not {v[0]for v in teach}&{v[2]for v in data}
        order=list(batches(i))
        assert len(order)==STEPS and N*8==len(order)*B
        for a in ARMS:
            s,=input_proof[i,a]
            check,=exams[i,a]
            for k in ("first","projection","surface","order","model","lexicon","examples","tokens",
                      "pieces","distinct","alpha","version","steps","parameters","clip","size"):
                assert s[k]==first[k]
            assert s["parameters"]==8966 and s["steps"]==STEPS and s["replay"]==10
            assert s["examples"]==pin(teach)and s["order"]==pin(order)
            steps0=training[i,a]
            assert len(steps0)==STEPS and pin(steps0)==s["updates"]and s["last"]==steps0[-1]["net"]
            assert all(v["j"]==k+1 and v["pieces"]>0 for k,v in enumerate(steps0))
            assert sum(t["pieces"]for t in steps0)==8*s["pieces"]
            assert all((t["pieces"],t["yes"])==(q["pieces"],q["yes"])
                       for t,q in zip(steps0,training[i,"joint"],strict=True))
            trace=traces[i,a]
            assert len(trace)==len(data)and pin(trace)==check["items"]and check["deck"]==pin(data)
            assert s["final"]==check["final"] and check["tokens"]==sum(v["length"]for v in trace)
            for j,(v,t)in enumerate(zip(trace,data,strict=True)):
                panel,index,q,label,other=t
                assert (v["index"],v["panel"],v["group"],v["case"])==(j,panel,index,pin(q))
                assert 0<=v["delta"]<=200 and 0<=v["second"]<=v["first"]<=SCALE
                assert 0<=v["strongest"]<=v["mass"]<=v["total"]
                assert all(0<=v[k]<=SCALE for k in ("read0","read1"))
                if a in ("joint","fade"):assert v["read0"]==v["read1"]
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
                summary.append(dict(seed=i,arm=a,panel=key,n=n,size=size,items=len(group),
                    one=sum(result(v)for v in group),first=u,last=w,complete=sum(z),limit=BASE[key],
                    rival=sum(v["winner"]==2 for v in group),cosine=round(rate/len(group)),ok=int(ok)))
        for a in ARMS:
            current=[v for v in summary if v["seed"]==i and v["arm"]==a]
            counts={k:sum(scores[a,k])for k in SETS}
            losses=max(sum(scores["split",k])-counts[k]for k in SETS)
            joint=min(counts[k]-sum(scores["joint",k])for k in POST)
            gain=int(joint>=24 and all(counts[k]>=BASE[k]for k in (*POST,"cancelled")))
            advance=int(gain and all(v["ok"] for v in current if v["panel"]not in POST))
            swap=[v for v in swaps if v["seed"]==i and v["arm"]==v["part"]==a]
            authority=int(all(v["passed"]for v in swap))if len(swap)==3 else -1
            gate.append(dict(seed=i,arm=a,**counts,minimum_gain=joint,local=gain,advances=advance,
                  mechanism=authority,max_loss=losses,close=int(advance and losses<=2)))
            if a=="split":continue
            for key in SETS:
                one,two=scores["split",key],scores[a,key]
                changes.append(dict(seed=i,arm="split",control=a,panel=key,n=len(one),
                       split=sum(one),other=sum(two),up=sum(x>y for x,y in zip(one,two)),
                       down=sum(x<y for x,y in zip(one,two))))
    return dict(summary=summary,changes=changes,gate=gate,swaps=swaps)


def verify():
    results=total(*(list(rows(k,"twinlamp"))for k in ("fits","steps","runs","items")))
    assert all(v==list(rows(k,"twinlamp"))for k,v in results.items())
    for v in results["gate"]:print("TWINLAMP",*v.values())
    return results


if __name__=="__main__":verify()
