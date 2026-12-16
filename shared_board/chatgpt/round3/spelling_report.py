"""R3Z. Reconstruct all scores and paired intervals from saved free replies."""
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from spelling_test import (verify,OUT,proof,CODE,COUNT,PARENT,SEEDS,OTHER_SEEDS,GAPS,stories,retained)
from topic_report import read,check,write,exact


def retention(arm,seed,result,parent,groups):
    for name,group in groups.items():
        check(result[name],group)
    d=dict(model=arm,seed=seed)
    fail=[]
    for site,k,field in [("five","name","name"),("mixed","known","known"),("two","ordinary","ordinary"),
                         ("two","new_words","reworded"),("five","draw","draw"),("five","cup","cup"),
                         ("mixed","memory","memory"),("two","blank","blank"),
                         ("mixed","unknown","unseen"),("mixed","named","named")]:
        d[field]=exact(result[site],k)
        if field not in ("blank","unseen","named") and d[field]<exact(parent[site],k)-3:
            fail.append(field)
    d["preserved"]=int(not fail)
    for k in ("name","draw","late","unknown","tell","correct","cup","lamp","count","all"):
        field="invented_"+k
        d[field]=exact(result["more"],k)
        if k in ("name","draw") and d[field]<80:
            fail.append(field)
    d.update(failed="|".join(fail),passed=int(not fail))
    return d


def stats(entry,data,control=False):
    main=entry["main"]
    n=len(data)//2
    values=check(main,data).reshape(2,n,9)
    keys="intro second social first follow edit neighbour revised missing".split()
    assert [v[2] for v in data[0]]==keys
    both=values.min(0)
    freq={k:values[:,:,j].mean(0) for j,k in enumerate(keys)}
    freq.update({"pair_"+k:both[:,j] for j,k in enumerate(keys)})
    freq.update(pair_all=both.min(1),one_all=values.min(2).mean(0))
    # The model output may be a known name substituted in a correct frame.
    # Record whole answers for the grade and a separate count of exact prefixes.
    for key,j in (("first",3),("follow",4),("edit",5),("revised",7)):
        prefix=[r[j][1].rsplit(" ",1)[0]+" " for r in data]
        start=np.array([q[j].startswith(p) for p,q in zip(prefix,main["sentences"],strict=True)])
        freq["prefix_"+key]=start.reshape(2,n).mean(0)
    if not control:
        part=[row[:4] for row in data]
        for trial in ("exchange","erase"):
            alt=entry[trial]
            raw=check(alt,part)
            for k in ("inputs","choices","limits","sentences"):
                assert [x[:3] for x in main[k]]==[x[:3] for x in alt[k]]
            freq[trial]=raw[:,3].reshape(2,n).min(0)
        swapped=entry["exchange"]
        moved=np.asarray([int(swapped["sentences"][i][3]==data[(i+n)%(n*2)][3][1] and
                       not swapped["limits"][i][3]) for i in range(2*n)]).reshape(2,n)
        freq.update(donor=moved.mean(0),pair_donor=moved.min(0),
                    loss=freq["pair_first"]-freq["erase"],swap_loss=freq["pair_first"]-freq["exchange"])
    return freq


def recount(code=CODE,steps=COUNT,panels=retained,twins=stories,salts=SEEDS,others=OTHER_SEEDS):
    root=OUT/code
    groups=panels(others)
    worlds={f"{s}_{key}":twins(s,key) for s in salts for key in GAPS}
    cases={k:proof(p) for k,p in {**groups,**worlds}.items()}
    rows=[]
    combined=[]
    uncertainty=[]
    for seed in range(1,4):
        verify(seed,code,steps)
        d=read(root,f"test_{seed}.json")
        assert d["seed"]==seed and cases==d["proof"]
        for f in "CG":
            tag=f+str(seed)
            source=d[f+"Y"]
            fit=read(root,tag+"_fit.json")
            previous={}
            for suffix in ("Y","Z"):
                arm=f+suffix
                raw=suffix=="Y"
                entry=d[arm]
                check_id=entry["identity"]
                assert check_id["ear"]==fit["prior"] and check_id["selector"]==fit["router"]
                assert check_id["bridge"]==("" if raw else fit["final"])
                assert entry["retained"].keys()==groups.keys() and entry["pairs"].keys()==worlds.keys()
                rows.append(retention(arm,seed,entry["retained"],source["retained"],groups))
                for key,panel in worlds.items():
                    result=entry["pairs"][key]
                    a=stats(result,panel,raw)
                    n=len(panel)//2
                    salt,style=key.split("_")
                    meta=dict(model=arm,seed=seed,salt=int(salt),style=style)
                    marks=dict(pair_first=85,pair_follow=85,pair_revised=85,intro=90,second=90,edit=90,
                               neighbour=90,missing=90,pair_all=70)
                    if raw:
                        previous[key]=a
                    else:
                        assert 0<=result["distinct"]<=n
                        marks.update(donor=85,loss=50)
                        for field in ("pair_first","pair_follow","pair_revised","pair_all"):
                            a["gain_"+field]=a[field]-previous[key][field]
                    gen=np.random.default_rng(66109+int(salt))
                    samples=gen.multinomial(n,np.full(n,1/n),size=2000)
                    pct={}
                    for k,arr in a.items():
                        rate=arr.mean()*100
                        low,high=np.percentile((samples @ arr)*100/n,[2.5,97.5])
                        pct[k]=rate
                        uncertainty.append(dict(**meta,key=k,rate=rate,low=low,high=high))
                    failed=[k for k,v in marks.items() if pct[k]<v]
                    combined.append(dict(**meta,**pct,distinct=result.get("distinct",""),
                                         passed=int(not failed),failed="|".join(failed)))
    write(root/"per_panel.csv",rows)
    write(root/"paired.csv",combined)
    write(root/"intervals.csv",uncertainty)
    for r in rows:
        subset=[p for p in combined if (p["model"],p["seed"])==(r["model"],r["seed"])]
        print(r["model"],r["seed"],sum(q["passed"] for q in subset),len(subset),r["failed"])


if __name__=="__main__":
    recount()
