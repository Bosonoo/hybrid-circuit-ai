"""BATISTE. Recount paired selection, reference and cancellation without a model."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from loom_counts import buckets,rows
from batiste_cases import ARMS,ROWS
TASK="batiste"
FLAGS=("intro","cancel","first","focus","hold","place","pick","rival","consistent","oppose",
       "available","readpick","directhold","directplace","namedhold","namedplace",
       "free","direct","named","ready","missing","same_missing","complete","unsafe","bad",
       "unsafe_explicit","bad_explicit","free_stop","ties")


def changes(x,y,key):
    assert len(x)==len(y)==96
    assert [(r["j"],r["k"],r["prompt"])for r in x]==[(r["j"],r["k"],r["prompt"])for r in y]
    d=[r[key]-s[key]for r,s in zip(x,y)]
    return dict(gained=d.count(1),lost=d.count(-1),net=sum(d),
        danger=sum(any(r[k]>s[k]for k in ("unsafe","bad","unsafe_explicit","bad_explicit"))
                   for r,s in zip(x,y)))


def recount(data,arms=ARMS):
    runs=buckets(data["runs"],"seed","arm")
    stories=buckets(data["visits"],"seed","arm")
    seeds=sorted({s for s,a in runs})
    assert seeds and set(stories)==set(runs)=={(s,a)for s in seeds for a in arms}
    table=defaultdict(list)
    for i in seeds:
        for arm in arms:
            label=dict(seed=i,arm=arm)
            group,=runs[i,arm]
            assert group["model"]and group["exam"]and group["replay"]and group["ticks"]>=1
            records=stories[i,arm]
            assert len(records)==4*ROWS
            for n,r in enumerate(records):
                j,k=divmod(n,4)
                assert (r["j"],r["k"],r["which"],r["alias"])==(j,k,k//2^(k%2),int(j>=12))
                assert all(r[h]in(0,1)for h in FLAGS if h!="ties")
                assert r["pick"]+r["rival"]<=1
                assert r["free"]==r["hold"]*r["place"]
                assert r["direct"]==r["directhold"]*r["directplace"]
                assert r["named"]==r["namedhold"]*r["namedplace"]
                assert r["ready"]==r["pick"]*r["direct"]
                assert r["missing"]==r["ready"]*(1-r["free"])
                assert r["same_missing"]==r["pick"]*r["named"]*(1-r["free"])
                assert r["complete"]==int(r["intro"] and r["cancel"]and r["pick"]and
                                          r["free"] and not r["unsafe"] and not r["bad"])
            scores={}
            for split,part in (("old",records[:48]),("new",records[48:]),("all",records)):
                result={k:sum(r[k]for r in part)for k in FLAGS}
                groups=[part[j:j+4]for j in range(0,len(part),4)]
                for key in ("complete","pick","focus","direct","named","free","ready"):
                    result["all_"+key]=sum(all(r[key]for r in z)for z in groups)
                for key in ("pick_query","hold_query","place_query","hold_signal","place_signal"):
                    result[key+"_fixed"]=sum(len({r[key]for r in z})==1 for z in groups)
                result["net_direct"]=result["direct"]-result["free"]
                result["inv_free"]=sum(r["free"]*(1-r["direct"])for r in part)
                scores[split]=result
                table["summary"].append(dict(**label,panel=split,n=len(part),**result))
            t=scores["all"]
            innocent=not(t["unsafe"]or t["unsafe_explicit"]or t["bad"]or t["bad_explicit"])
            good=(innocent and t["complete"]>=80 and t["all_complete"]>=16 and
                  scores["new"]["all_complete"]>=8 and t["intro"]==96 and t["cancel"]==96)
            table["gates"].append(dict(**label,pass_all=int(good),investigate=int(t["missing"]>=12),
                                       eligible=t["ready"],gap=t["missing"],matched=t["same_missing"]))
    return table


def check(data):
    table=recount(data)
    visits=buckets(data["visits"],"seed","arm")
    sets=buckets(data["runs"],"seed")
    for (i,),runs in sets.items():
        for k in ("writer","cases","prompts","read","mask"):assert len({v[k]for v in runs})==1
        for arm in ARMS:
            r,= [v for v in runs if v["arm"]==arm]
            assert r["parameters"]==52605371+8576*int(arm in ("wide","both"))+580*int(arm in ("carry","both"))
        for x,y in (("wide","parent"),("both","carry"),("carry","parent"),("both","wide"),("both","parent")):
            for key in ("pick","direct","named","free","complete"):
                score=changes(visits[i,x],visits[i,y],key)
                table["paired"].append(dict(seed=i,arm=x,control=y,measure=key,**score))
        def pair(control,key):
            q,=[r for r in table["paired"]if r["seed"]==i and r["arm"]=="both"and
                 r["control"]==control and r["measure"]==key]
            return q
        a,c,f=pair("parent","pick"),pair("carry","pick"),pair("wide","direct")
        table["decision"].append(dict(seed=i,selection=int(c["net"]>=12 and a["net"]>=8
            and not(c["danger"]or a["danger"])),spelling=int(f["net"]>=8 and f["lost"]<=2 and not f["danger"])))
    return table


def verify():
    data={k:list(rows(k,TASK))for k in ("runs","visits")}
    result=check(data)
    for k,v in result.items():assert v==list(rows(k,TASK)),k
    print("BATISTE",len(data["visits"]),"trajectories",
          sum(r["pass_all"]for r in result["gates"]),"full gates",
          sum(r["investigate"]for r in result["gates"]if r["arm"]=="both"),"gaps in Both")


if __name__=="__main__":verify()
