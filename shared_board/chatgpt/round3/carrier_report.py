"""R3ZR. Recompute from synthetic messages, preserving the failed replay."""
from pathlib import Path
import re
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from carrier_test import verify,retained,twins,SALTS,OTHER,CODE,GAPS,OUT,proof
from spelling_report import retention,stats,read,write
from spelling_audit import audit


def recount(code=CODE,panels=retained,twins=twins,salts=SALTS,others=OTHER):
    root=OUT/code
    groups=panels(others)
    worlds={f"{s}_{key}":twins(s,key) for s in salts for key in GAPS}
    cases={k:proof(p) for k,p in {**groups,**worlds}.items()}
    rows=[]
    combined=[]
    uncertainty=[]
    for seed in range(1,4):
        verify(seed)
        d=read(root,f"test_{seed}.json")
        assert d["seed"]==seed and cases==d["proof"]
        for f in "CG":
            tag=f+str(seed)
            source=d[f+"Y"]
            fit=read(OUT/'R3Z',tag+"_fit.json")
            previous={}
            trials={}
            for suffix in ("Y","Z","R"):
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
                        if suffix=="Z":
                            trials[key]=a
                        else:
                            heard=[x[0] for x in result["main"]["inputs"]]
                            a["same"]=np.asarray([int(x==y) for x,y in zip(heard[:n],heard[n:],strict=True)])
                            a["zero_rex"]=np.array([not any(re.search(r"\bRex\b",got,re.I) and
                                  got!=line[1] for got,line in zip(guess,row,strict=True))
                                  for guess,row in zip(result["main"]["sentences"],panel,strict=True)
                                  ]).reshape(2,n).min(0).astype(float)
                            a["extra_first"]=a["pair_first"]-trials[key]["pair_first"]
                            a["extra_all"]=a["pair_all"]-trials[key]["pair_all"]
                            marks.update(same=95,zero_rex=100)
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
                    if suffix=="R" and int(salt)!=969503 and pct["extra_all"]<=-4.:
                        failed.append("extra_all")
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
    audit(CODE,SALTS,twins,("CZ","CR","GZ","GR"))
