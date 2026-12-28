"""UNDERLAY. Verify frozen deposits, earlier targets and the original gates."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from fullspan_counts import (rows,buckets,examine,PAIRS,PICKS,ORDER,LIMITS,
        differences,B,N,STEPS,strict,EARLY,SAFETY,OTHER)
from hasp_cases import course,pin,batches,exam

DEPOSITS=("full","store")
ARMS=tuple(a+"_"+b for a in DEPOSITS for b in ("order","supported"))


def training(train,tape,seed,peers,reference):
    a=train["arm"]
    assert train["seed"]==seed and a in ARMS and train["parameters"]==1042
    assert train["rate"]==10000 and train["total"]==N and train["steps"]==STEPS
    assert train["batch"]==B and train["replay"]==10
    assert train["switched"]+train["agreed"]+train["kept"]==3776
    assert train["order"]==pin(list(batches(seed)))and train["course"]==pin(course(seed,"weave"))
    assert train["parent"]==reference["exam"]and train["extra"]==reference["reader"]
    assert pin(tape)==train["updates"]and len(tape)==STEPS
    assert tape[-1]["net"]==train["last"]!=train["first"]
    assert sum(t["pieces"]for t in tape)==train["examples"]*8
    for j,t in enumerate(tape,1):
        assert t["j"]==j and 0<=t["agreement"]<=B and 0<=t["sharp"]<=B and t["loss"]>=0
    assert all(train[k]==peers["full_order"][k]for k in ("first","order","course","tape","start","examples",
           "extra","projection","model","lexicon","surface","version","deck","scripts"))
    same=peers[a.split("_")[0]+"_order"]
    assert all(train[k]==same[k]for k in ("storage","switched","kept","agreed","origin","parent"))


def total(fits,steps,runs,items):
    data=exam()
    proof={(v["seed"],v["arm"]):v for v in rows("runs","fullspan")}
    controls=buckets((v for v in rows("items","fullspan")if v["arm"]in ("full_quick","store_quick")),"seed","arm")
    train={(v["seed"],v["arm"]):v for v in fits}
    logs={(v["seed"],v["arm"]):v for v in runs}
    history=buckets(steps,"seed","arm")
    trace=buckets(items,"seed","arm")
    assert train and set(train)==set(logs)==set(history)==set(trace)
    assert len(train)==len(fits)==len(runs) and len({v["scripts"]for v in runs})==1
    panels=[];changes=[];gate=[];verdict=[]
    for i in sorted({v["seed"]for v in runs}):
        scores={};earlier={};absolute={}
        peers={a:train[i,a]for a in ARMS}
        for a in ("full_quick","store_quick",*ARMS):
            control=a.split("_")[0]+"_quick"
            parent=controls[i,control]
            if a==control:r=parent
            else:
                v=peers[a]
                training(v,history[i,a],i,peers,proof[i,control])
                r=trace[i,a]
                s=logs[i,a]
                assert pin(r)==s["items"]and s["parent"]==v["parent"]and s["final"]==v["final"]
                assert s["course"]==v["proof"]and s["tokens"]==sum(t["length"]for t in r)
                assert s["deck"]==pin(data)==v["deck"]and 0<=s["delta"]<4000
            ok,pick,pan=examine(r,parent,data,i,a)
            scores[a]=ok
            panels.extend(pan)
            if a!=control:
                for name in (control,"full_quick")if control!="full_quick"else(control,):
                    changes.extend(differences(i,name,a,scores[name],ok))
            values={k:sum(v)for k,v in ok.items()}
            core=all(values[k]>=LIMITS[k]for k in (*PAIRS,"after","delay","cancelled","same","switch","quiet"))
            old=all(values[k]>=LIMITS[k]for k in ORDER if k not in PICKS)
            absolute[a]=int(old and core)
            earlier[a]=sum(values[k]for k in EARLY)
            gate.append(dict(seed=i,arm=a,**values,read_both=sum(pick["both"]),earlier_sum=earlier[a],
                             core=int(core),old=int(old),absolute=absolute[a]))
        for base in DEPOSITS:
            candidate=base+"_supported"
            reference="full_quick"
            natural=base+"_quick"
            left,right=scores[reference],scores[candidate]
            decline=max(sum(left[k])-sum(right[k])for k in OTHER)
            spoiled=sum(a>b for k in SAFETY for a,b in zip(left[k],right[k],strict=True))
            fixed=sum(a<b for k in SAFETY for a,b in zip(left[k],right[k],strict=True))
            row_loss=sum(strict(a)>strict(b) for a,b in
                zip(controls[i,reference],trace[i,candidate],strict=True)if a["panel"]in SAFETY)
            direct=earlier[base+"_order"]
            value=earlier[candidate]
            relative=int(value>=earlier[reference]+12 and value>=direct+4 and decline<=2 and spoiled==0)
            verdict.append(dict(seed=i,arm=candidate,baseline=earlier[reference],matched=earlier[natural],
                    nominal=direct,supported=value,improvement=value-earlier[reference],over=value-direct,
                    decline=decline,spoiled=spoiled,repaired=fixed,row_spoils=row_loss,relative=relative,
                    absolute=absolute[candidate],passed=int(base=="full"and relative and absolute[candidate])))
    return dict(panels=panels,gate=gate,changes=changes,verdict=verdict)


def verify():
    tables=total(*(list(rows(k,"underlay"))for k in ("fits","steps","runs","items")))
    for k,v in tables.items():assert list(rows(k,"underlay"))==v
    for v in tables["verdict"]:print("UNDERLAY",v)


if __name__=="__main__":verify()
