"""JOINERY. Compare free writing to the unchanged Quick author on the exact same requests."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from joinery_cases import ARMS,pin
from vignette_counts import strict,rows,buckets,pairs,row,deck,PANELS

READINGS=("quick",*ARMS)
METRICS=("chosen","problem","action","effect","facts","whole","later","silent")


def total(runs,items,prior):
    old=[r for r in rows("runs","vignette")if r["arm"]=="quick"]
    original=[r for r in rows("items","vignette")if r["arm"]=="quick"]
    previous=[r for r in rows("prior","vignette")if r["arm"]=="quick"]
    scores=buckets([*original,*items],"seed","arm")
    controls=buckets([*previous,*prior],"seed","arm")
    surfaces=buckets((r for r in rows("request","joinery")if r["surface"]=="current"),"seed","arm")
    fits={(r["seed"],r["arm"]):r for r in rows("runs","joinery")}
    refs={(r["seed"],r["arm"]):r for r in [*runs,*old]}
    seeds=sorted({r["seed"]for r in runs})
    assert seeds and len(runs)==len(seeds)*2 and len(items)==480*len(runs)and len(prior)==216*len(runs)
    assert len({u["scripts"]for u in runs})==1
    tests=[];contrast=[];prior_scores=[];agreement=[];verdict=[]
    for i in seeds:
        live={}
        status={}
        reference=refs[i,"quick"]
        for a in READINGS:
            r=refs[i,a]
            assert r["deck"]==pin(deck())and r["n"]==52723247 and r["width"]==28494
            assert all(r[k]==reference[k]for k in ("start","body","prior","contact","inputs","paired"))
            if a!="quick":
                assert r["parent"]==reference["model"]and r["model"]!=r["parent"]
                teacher=fits[i,a]
                assert (r["offset"],r["course"],r["changed"])==(teacher["final"],teacher["course"],teacher["retuned"])
            earlier=controls[i,a]
            assert len(earlier)==216 and r["regression"]==pin(earlier)
            prior_scores.append(dict(seed=i,arm=a,n=len(earlier),
                   **{k:sum(q[k]for q in earlier)for k in ("whole","later","problem","effect","ready","blocked","strict")},
                   withdrawn=sum(q["silent"]for q in earlier if q["target"]<0)))
            corpus=scores[i,a]
            assert len(corpus)==480 and r["items"]==pin(corpus)
            measured=surfaces[i,a]
            delta=diff=0
            for current,check,first in zip(corpus,measured,scores[i,"quick"],strict=True):
                assert all(current[k]==check[k]==first[k]for k in ("cue","j","side","panel"))
                assert current["chosen"]==strict(current)
                diff+=int(current["chosen"]!=check["chosen"])
                delta=max(delta,max(abs(current[k]-check[k])for k in
                                   ("level0","level1","mass","first","second","strongest","total")))
            agreement.append(dict(seed=i,arm=a,different=diff,max_error=delta))
            live[a]={p:[r for r in corpus if r["panel"]==p]for p in PANELS}
            for p,group in live[a].items():tests.append(row(i,a,p,group))
            status[a]=dict(old=sum(q["whole"]for q in earlier),
                         blocked=sum(q["blocked"]for q in [*earlier,*corpus]),
                         opening=sum(not q["ready"]for q in [*earlier,*corpus]),
                         refusal=sum(not q["silent"]for q in [*earlier,*corpus]if q["target"]<0))
        for baseline,candidate in (("quick","lead"),("quick","link"),("lead","link")):
            for p in PANELS:
                x=live[baseline][p];y=live[candidate][p]
                changed=sum(u["story"]!=v["story"]for u,v in zip(x,y,strict=True))
                for key in METRICS:
                    for size in (1,2):
                        l,r=[pairs(u,key)if size==2 else [f[key]for f in u]for u in (x,y)]
                        contrast.append(dict(seed=i,baseline=baseline,arm=candidate,panel=p,
                           metric=key,size=size,n=len(l),before=sum(l),after=sum(r),different=changed,
                           fixed=sum(u<v for u,v in zip(l,r)),spoiled=sum(u>v for u,v in zip(l,r))))
        n=lambda arm,p="switch",k="problem":sum(pairs(live[arm][p],k))
        old,lead,link=[n(a)for a in READINGS]
        complete=n("link","switch","whole")
        primary=int(link>=24 and complete>=12 and link>=old+6 and link>=lead+2)
        retained=int(all(n("link",p)>=max(24,n("quick",p)-2)for p in ("after","reserved","same"))
             and status["link"]["old"]>=status["quick"]["old"]-2)
        safe=int(not any(status["link"][k]for k in ("blocked","opening","refusal")))
        verdict.append(dict(seed=i,quick=old,lead=lead,link=link,whole=complete,
            earlier=status["quick"]["old"],**status["link"],primary=primary,retained=retained,safe=safe,
            passed=int(primary and retained and safe)))
    return dict(summary=tests,changes=contrast,earlier=prior_scores,check=agreement,gate=verdict)


def verify():
    t=total(*(list(rows(k,"joinerylive"))for k in ("runs","items","prior")))
    for k,v in t.items():assert list(rows(k,"joinerylive"))==v,k
    for r in t["gate"]:print("JOINERYLIVE",r)


if __name__=="__main__":verify()
