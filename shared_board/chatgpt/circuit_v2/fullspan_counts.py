"""FULLSPAN. Two practice factors, crossed with the unchanged Quick intervention."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from wicket_counts import (rows,buckets,examine,joined,PAIRS,PICKS,ORDER,LIMITS,
    c,pin,exam,differences,N,B,STEPS)
from pivot_counts import strict
ARMS=("full","store","choose","together")
EARLY=("early","late","new","recast")
OTHER=tuple(k for k in ORDER if k not in EARLY)+("both","revised","same","switch","quiet")
SAFETY=("withdraw","cancel","ordinary")


def training(train,ref,progress):
    a=train["arm"]
    assert a in ARMS[1:]and train["parameters"]==8966 and train["replay"]==10
    assert train["alpha"]==200000 and train["first"]!=train["last"]
    assert all(train[k]==ref[k]for k in ("seed","first","parameters","pieces","size","total","steps","examples",
        "distinct","order","tokens","version","start","clip","lexicon","model","projection","receipt","surface","ticks","alpha"))
    assert pin(progress)==train["updates"]and len(progress)==STEPS
    assert progress[-1]["net"]==train["last"]
    assert sum(t["count"]for t in progress)==4096*8
    assert sum(t["positive"]for t in progress)==3776*8
    assert sum(t["active"]for t in progress)==1536*8
    assert sum(t["pieces"]for t in progress)==train["pieces"]*8
    for j,t in enumerate(progress,1):
        assert t["j"]==j and 0<=t["positive"]<=t["count"]<=B and t["count"]+t["active"]<=B
        total=t["base"]+.5*(t["ordinal"]+t["end"]+t["decision"])
        if a!="choose":total+=.5*t["earlier"]
        if a!="store":total+=.5*t["choice"]
        assert abs(total-t["loss"])<=200


def total(fits,steps,runs,items):
    data=exam()
    series=buckets(steps,"seed","arm")
    receipts={(r["seed"],r["arm"]):r for r in fits}
    original={r["seed"]:r for r in rows("fits","staystitch")if r["arm"]=="full"}
    quick={r["seed"]:r for r in rows("fits","bridle")if r["arm"]=="quick_true"}
    run={(r["seed"],r["arm"]):r for r in runs}
    controls=buckets((r for r in rows("items","bridle")if r["arm"]=="quick_true"),"seed")
    traces=buckets(items,"seed","arm")
    seeds=sorted({s["seed"]for s in fits})
    assert seeds and len(fits)==len(series)==3*len(seeds)and len(runs)==len(traces)==8*len(seeds)
    assert set(receipts)==set(series)and set(run)==set(traces)
    assert len(set(r["scripts"]for r in fits))==len(set(r["scripts"]for r in runs))==1
    panels=[];changes=[];gate=[];groups=[];compare=[];effects=[]
    for i in seeds:
        for a in ARMS[1:]:training(receipts[i,a],original[i],series[i,a])
        for mode in ("native","quick"):
            scores={}
            paths={}
            for a in ARMS:
                label=a+"_"+mode
                r=run[i,label]
                basis=original[i]if a=="full"else receipts[i,a]
                seq=traces[i,label]
                parent=traces[i,a+"_native"]
                assert r["final"]==basis["final"]and r["reader"]==("off"if mode=="native"else quick[i]["last"])
                assert r["items"]==pin(seq)and r["deck"]==pin(data)and 0<=r["delta"]<=4000
                assert r["tokens"]==sum(v["length"]for v in seq)
                if label=="full_quick":
                    assert len(controls[i,])==len(seq)
                    assert all(all(t[k]==v for k,v in z.items()if k!="arm")for z,t in zip(seq,controls[i,],strict=True))
                ok,picked,pan=examine(seq,parent,data,i,label)
                paths[a]=seq
                scores[a]=ok
                panels.extend(pan)
                for j in range(48):
                    groups.append(dict(seed=i,arm=label,j=j,**{k:ok[k][j]for k in (*PICKS,"quiet",*PAIRS)},
                        **{"read_"+k:v[j]for k,v in picked.items()}))
                if a!="full":changes.extend(differences(i,"full_"+mode,label,scores["full"],ok))
                values={k:sum(v)for k,v in ok.items()}
                decline=max(sum(scores["full"][k])-values[k]for k in OTHER)
                core=all(values[k]>=LIMITS[k]for k in (*PAIRS,"after","delay","cancelled","same","switch","quiet"))
                earlier_ok=all(values[k]>=LIMITS[k]for k in ORDER if k not in PICKS)
                gate.append(dict(seed=i,arm=label,**values,read_both=sum(picked["both"]),
                   earlier_sum=sum(values[k]for k in EARLY),core=int(core),earlier=int(earlier_ok),decline=decline,
                   absolute=int(core and earlier_ok)))
            for p in scores["full"]:
                f,s,q,t=(sum(scores[a][p])for a in ARMS)
                effects.append(dict(seed=i,mode=mode,panel=p,n=len(scores["full"][p]),full=f,
                    store=s,choose=q,together=t,storage_sum=s+t-f-q,choice_sum=q+t-f-s,interaction=t-s-q+f))
            before=paths["full"]
            after=paths["together"]
            spoiled=sum(strict(x)and not strict(y)for x,y in zip(before,after,strict=True)if x["panel"]in SAFETY)
            fixed=sum(not strict(x)and strict(y)for x,y in zip(before,after,strict=True)if x["panel"]in SAFETY)
            pref=[r for r in gate if r["seed"]==i and r["arm"].endswith("_"+mode)]
            f,s,q,t=(r["earlier_sum"]for r in pref)
            dec=gate[-1]["decline"]
            absolute=gate[-1]["absolute"]
            conditional=int(t-f>=12 and t-max(s,q)>=4 and dec<=2 and spoiled==0)
            compare.append(dict(seed=i,mode=mode,full=f,store=s,choose=q,together=t,gain=t-f,
                 over=t-max(s,q),loss=dec,repaired=fixed,spoiled=spoiled,relative=conditional,absolute=absolute,
                 passed=int(mode=="quick"and absolute and conditional)))
    return dict(panels=panels,changes=changes,groups=groups,gate=gate,compare=compare,effects=effects)


def verify():
    r=total(*(list(rows(k,"fullspan"))for k in ("fits","steps","runs","items")))
    assert all(v==list(rows(k,"fullspan"))for k,v in r.items())
    for entry in r["compare"]:print("FULLSPAN",entry)
    return r


if __name__=="__main__":verify()
