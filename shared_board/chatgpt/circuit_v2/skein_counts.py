"""SKEIN. Public count and checks, independent of the checkpoint and raw outputs."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from loom_counts import rows,buckets
ARMS=("sham","carry","switch","given","other")
TASK="skein"


def count(data):
    public=defaultdict(list)
    outcomes=buckets(data["visits"],"seed","arm")
    matched=buckets((r for r in rows("visits","batiste")if r["arm"]=="both"),"seed")
    origin={s["seed"]:s for s in rows("runs","batiste")if s["arm"]=="both"}
    seeds=[r["seed"]for r in data["runs"]]
    assert seeds and len(set(seeds))==len(seeds)
    assert set(outcomes)=={(s,a)for s in seeds for a in ARMS}
    for record in data["runs"]:
        i=record["seed"]
        assert record["original"]==origin[i]["exam"]and record["model"]==origin[i]["model"]
        source=matched[i,]
        control=outcomes[i,"sham"]
        assert len(control)==len(source)==96
        for r,x in zip(control,source):
            assert r["j"]==x["j"]and r["k"]==x["k"]and r["proof"]==x["free_hash"]
            assert all(r[h]==x[h]for h in ("hold","place","free","available","cancel","pick","complete"))
        t={}
        for arm in ARMS:
            d=outcomes[i,arm]
            assert len(d)==96
            for x,r in zip(source,d):
                assert (x["j"],x["k"],x["prompt"])==(r["j"],r["k"],r["prompt"])
                assert r["hold"]*r["place"]==r["free"]
                assert r["free"]+r["opposite"]<=1
                assert r["available"]==r["read_owner"]*r["read_at"]
            for label,indices in (("all",list(range(96))),("new",list(range(48,96))),
                                ("picked",[n for n,r in enumerate(source)if r["pick"]]),
                                ("address",[n for n,r in enumerate(source)if r["focus"]])):
                keys=("pick","hold","place","free","opposite","read_owner","read_at","available",
                      "cancel","unwanted","withdraw","bad","complete","spoken","hint")
                z={h:sum(d[n][h]for n in indices)for h in keys}
                for key,pref in (("free",""),("opposite","other_")):
                    delta=[d[n][key]-control[n][key]for n in indices]
                    z.update({pref+"net":sum(delta),pref+"fixed":delta.count(1),pref+"spoiled":delta.count(-1)})
                z["new_violations"]=sum(d[n]["withdraw"]>control[n]["withdraw"]for n in indices)
                z["groups"]=sum(all(d[w]["free"]for w in range(k,k+4))for k in indices
                                 if k%4==0 and all(w in indices for w in range(k,k+4)))
                public["summary"].append(dict(seed=i,arm=arm,panel=label,n=len(indices),**z))
                if label=="all":t[arm]=z
        g,c,s=t["given"],t["carry"],t["switch"]
        public["decision"].append(dict(seed=i,carry=c["net"],donor=s["other_net"],given=g["net"],
              more=g["free"]-c["free"],extra=c["new_violations"],
              isolated=int(c["net"]>=12 and s["other_net"]>=12 and c["new_violations"]<=2),
              selection=int(g["free"]-c["free"]>=12),speech=int(g["free"]<48 and g["available"]>=72)))
    return public


def verify():
    data={k:list(rows(k,TASK))for k in ("visits","runs")}
    result=count(data)
    for k,v in result.items():assert v==list(rows(k,TASK)),k
    print("SKEIN",len(data["visits"]),"matched forks",sum(v["isolated"]for v in result["decision"]),"isolated signals")


if __name__=="__main__":verify()
