"""SIEVE. Verify unchanged reads, matched exposure and original requirements."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from fullspan_counts import (rows,buckets,examine,PAIRS,PICKS,ORDER,LIMITS,
        differences,B,N,STEPS,strict,EARLY,SAFETY,OTHER)
from hasp_cases import course,pin,batches,exam

DEPOSITS=("full","together")
ARMS=tuple(a+"_"+b for a in DEPOSITS for b in ("context","lexical","shuffled"))
VERSIONS=("enter","hold","both","lexical","shuffled")
TESTS=tuple(a+"_"+b for a in DEPOSITS for b in VERSIONS)
QUIET=(*SAFETY,"cancelled","quiet")


def training(train,tape,seed,peers,reference):
    a=train["arm"]
    assert train["seed"]==seed and a in ARMS and train["parameters"]==161
    assert train["rate"]==10000 and train["total"]==N and train["steps"]==STEPS
    assert train["batch"]==B and train["replay"]==10
    assert 0<train["positive"]<train["examples"]and train["moved"]>0
    assert train["order"]==pin(list(batches(seed)))and train["course"]==pin(course(seed,"weave"))
    assert train["parent"]==reference["exam"]and train["extra"]==reference["reader"]
    assert pin(tape)==train["updates"]and len(tape)==STEPS
    assert tape[-1]["net"]==train["last"]!=train["first"]
    assert sum(t["pieces"]for t in tape)==train["examples"]*8
    for j,t in enumerate(tape,1):
        assert t["j"]==j and 0<=t["kept"]<=t["positive"]<=t["pieces"] and 0<=t["extra"]<=t["pieces"]-t["positive"] and t["loss"]>=0
    assert all(train[k]==peers["full_context"][k]for k in ("first","order","course","tape","start","examples",
           "extra","projection","model","lexicon","surface","version","deck","scripts"))
    same=peers[a.split("_")[0]+"_context"]
    assert all(train[k]==same[k]for k in ("storage","states","moved","positive","origin","parent"))


    assert sum(t["positive"]for t in tape)==train["positive"]*8
    assert (train["targets"]==same["targets"])==(not a.endswith("_shuffled"))


def total(fits,steps,runs,items):
    data=exam()
    proof={(v["seed"],v["arm"]):v for v in rows("runs","fullspan")}
    controls=buckets((v for v in rows("items","fullspan")if v["arm"]in ("full_quick","together_quick")),"seed","arm")
    train={(v["seed"],v["arm"]):v for v in fits}
    logs={(v["seed"],v["arm"]):v for v in runs}
    history=buckets(steps,"seed","arm")
    trace=buckets(items,"seed","arm")
    seeds=sorted({s["seed"]for s in fits})
    assert seeds and set(train)==set(history)and set(logs)==set(trace)
    assert len(train)==len(fits)==len(seeds)*len(ARMS)
    assert len(logs)==len(runs)==len(seeds)*len(TESTS) and len({v["scripts"]for v in runs})==1
    panels=[];changes=[];gate=[];verdict=[];detail=[]
    for i in seeds:
        scores={};earlier={};absolute={}
        peers={a:train[i,a]for a in ARMS}
        for a in ARMS:training(peers[a],history[i,a],i,peers,proof[i,a.split("_")[0]+"_quick"])
        for a in ("full_quick","together_quick",*TESTS):
            family,version=a.split("_")
            control=family+"_quick"
            parent=controls[i,control]
            if a==control:r=parent
            else:
                v=peers[family+"_"+(version if version in ("lexical","shuffled")else "context")]
                r=trace[i,a]
                s=logs[i,a]
                assert pin(r)==s["items"]and s["parent"]==v["parent"]and s["final"]==v["final"]
                assert s["course"]==v["proof"]and s["tokens"]==sum(t["length"]for t in r)
                assert s["deck"]==pin(data)==v["deck"]and 0<=s["delta"]<4000
                expected=("hold",)if version=="enter"else ("write",)if version=="hold"else ()
                for x,y in zip(parent,r,strict=True):
                    assert all(x[k]==y[k]for k in ("read0","read1","length","case",*expected))
                    assert 0<=y["inside"]<=y["stored"]+10
                for (panel,),group in buckets(r,"panel").items():
                    detail.append(dict(seed=i,arm=a,panel=panel,n=len(group),
                        inside=sum(t["inside"]for t in group),outside=sum(t["stored"]-t["inside"]for t in group)))
            # The shared grader also verifies row identities and bounds. The sums CAN change here.
            ok,pick,pan=examine(r,r,data,i,a)
            scores[a]=ok
            panels.extend(pan)
            if a!=control:
                changes.extend(differences(i,control,a,scores[control],ok))
            values={k:sum(v)for k,v in ok.items()}
            core=all(values[k]>=LIMITS[k]for k in (*PAIRS,"after","delay","cancelled","same","switch","quiet"))
            old=all(values[k]>=LIMITS[k]for k in ORDER if k not in PICKS)
            absolute[a]=int(old and core)
            earlier[a]=sum(values[k]for k in EARLY)
            gate.append(dict(seed=i,arm=a,**values,read_both=sum(pick["both"]),earlier_sum=earlier[a],
                             core=int(core),old=int(old),absolute=absolute[a]))
        for base in DEPOSITS:
            by={v:sum(scores[base+"_"+v]["delay"])for v in ("quick",*VERSIONS)}
            candidate=base+"_both"
            reference=base+"_quick"
            left,right=scores[reference],scores[candidate]
            decline=max(sum(left[k])-sum(right[k])for k in left if k!="delay")
            spoiled=sum(a>b for k in QUIET for a,b in zip(left[k],right[k],strict=True))
            fixed=sum(a<b for k in QUIET for a,b in zip(left[k],right[k],strict=True))
            row_loss=sum(strict(p)and not strict(t)for p,t in zip(controls[i,reference],trace[i,candidate],strict=True)
                         if p["panel"]in QUIET)
            context=int(by["both"]>=by["lexical"]+4)
            both=int(by["both"]>=max(by["enter"],by["hold"])+4)
            gain=by["both"]-by["quick"]
            primary=int(by["both"]>=24 and by["both"]>=by["shuffled"]+6)if base=="together"else int(
                by["both"]>=45 or gain>=4)
            safe=int(decline<=2 and spoiled==0)
            verdict.append(dict(seed=i,arm=candidate,**by,gain=gain,earlier=earlier[candidate]-earlier[reference],
                    decline=decline,spoiled=spoiled,repaired=fixed,row_spoils=row_loss,context=context,joint=both,
                    primary=primary,safe=safe,relative=primary*safe,absolute=absolute[candidate],
                    passed=int(primary and safe and absolute[candidate])))
    return dict(panels=panels,gate=gate,changes=changes,retained=detail,verdict=verdict)


def verify():
    tables=total(*(list(rows(k,"sieve"))for k in ("fits","steps","runs","items")))
    for k,v in tables.items():assert list(rows(k,"sieve"))==v,k
    for v in tables["verdict"]:print("SIEVE",v)


if __name__=="__main__":verify()
