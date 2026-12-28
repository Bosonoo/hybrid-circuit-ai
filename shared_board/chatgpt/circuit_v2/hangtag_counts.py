"""HANGTAG. Recompute the examiner-only read comparisons."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from switchplate_counts import rows,buckets,changed,pin

CUTS=("full","plain","focus","rows","both","disconnect","wrong","sham")
KEYS=("top","before","following","suffix","address","holder","word","place","triple","opposite")


def total(runs,items):
    assert runs
    records=buckets(items,"seed")
    prior=buckets((v for v in rows("runs","bellwire")if v["source"]=="ballotboxrlive"),"seed")
    traces=buckets((v for v in rows("items","bellwire")if v["source"]=="ballotboxrlive"),"seed")
    summary=[];gates=[];sets=[]
    for r in runs:
        i=r["seed"]
        ref,=prior[i,]
        base=traces[i,];data=records[i,]
        assert r["trace"]==pin(ref)and ref["items"]==pin(base)and len(base)==288
        assert pin(data)==r["items"]and len(data)==len(CUTS)*288
        waves=buckets(data,"cut")
        assert all(dict(x,cut="sham")==y for x,y in zip(waves["full",],waves["sham",],strict=True))
        for a in CUTS:
            current=waves[a,]
            for q,t in zip(current,base,strict=True):
                assert all(q[k]==t[k]for k in ("seed","j","case","wording","test","order","prompt","target",
                                            "roleid","opened","contact","person"))
                assert q["actual_place"]==t["place"]
                assert sum(q[k]for k in ("top","before","following","suffix"))==1
                assert all(q[k]in (0,1)for k in KEYS)
                assert q["word"]*q["holder"]*q["place"]==q["triple"]
            for y in (0,1,2):
                idx=[j for j,v in enumerate(base)if v["target"]==y]
                s0=[waves["full",][j]for j in idx]
                sa=[current[j]for j in idx]
                assert len(s0)==96
                by_case=buckets(sa,"case")
                assert len(by_case)==12 and all(len(g)==8 for g in by_case.values())
                shift=changed(s0,sa,"triple")
                count=sum(all(p["triple"]for p in g)for g in by_case.values())
                summary.append(dict(seed=i,cut=a,target=y,n=len(sa),
                      **{k:sum(p[k]for p in sa)for k in KEYS},all_eight=count,
                      focus_ppm=round(sum(p["goal"]for p in sa)/len(sa)),
                      object_ppm=round(sum(p["mass"]for p in sa)/len(sa))))
                if y==0:
                    gates.append(dict(seed=i,cut=a,**shift,
                       promising=int(shift["after"]-shift["before"]>=12 and shift["spoils"]<=2)))
        for (j,),vs in buckets(waves["full",],"case").items():
            sets.append(dict(seed=i,case=j,n=len(vs),**{k:sum(p[k]for p in vs)for k in KEYS},
                 flips=int(0<sum(t["triple"]for t in vs)<len(vs))))
    return dict(summary=summary,gate=gates,cases=sets)


def verify():
    tab=total(list(rows("runs","hangtag")),list(rows("items","hangtag")))
    for k,v in tab.items():assert v==list(rows(k,"hangtag")),k
    for r in tab["gate"]:
        if r["cut"]in ("focus","rows","both","disconnect"):print("HANGTAG",r)


if __name__=="__main__":verify()
