"""R3FIELDR. Reconstruct every pen tick and pair all structural comparisons."""
from pathlib import Path
import json
import sys

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from return_test import make,arms,key,CODE,PARENT,TAGS,SETTLE,RHO,OUT,SALTS,PANELS
from field_report import N,validate,replay,measure,csv_rows,UPDATES


def report():
    torch.set_num_threads(1)
    root=OUT/CODE
    validate(OUT/PARENT,UPDATES)
    panels={(s,k):make(s,k) for s in SALTS for k in PANELS}
    rows=[]
    intervals=[]
    common={}
    for tag in TAGS:
        previous=json.loads((OUT/PARENT/(tag+"_fit.json")).read_text())
        data=json.loads((root/(tag+"_test.json")).read_text())
        assert data["tag"]==tag and data["checksum"]==previous["model"]
        assert data["steps"]==SETTLE and data["retention"]==RHO
        assert set(data["panels"])=={key(s,k,a) for s,k in panels for a in arms(k)}
        for (salt,kind),d in panels.items():
            results={}
            amounts={}
            for mode in arms(kind):
                name=key(salt,kind,mode)
                case=data["panels"][name]
                assert case["proof"]==d.evidence()
                if mode=="flat":
                    assert common.setdefault(name,case["actions"])==case["actions"]
                draw=replay(case["actions"],d)
                scores=measure(draw,d)
                amounts[mode]=float(draw[5].float().mean()),float(draw[7].float().mean())
                if mode=="exchange":
                    scores["donor"]=measure(draw,d,True)["success"]
                results[mode]=scores
            main=results["normal"]
            if kind=="detail":
                for k in ("old","local","brief"):
                    main[k+"_gain"]=main["components"].float()-results[k]["components"].float()
            if kind!="empty":
                main["advantage"]=main["clean"].float()-results["flat"]["clean"].float()
            for mode,scores in results.items():
                if mode!="normal":
                    scores["loss"]=main["success"].float()-scores["success"].float()
                gates={}
                if mode=="normal":
                    gates=dict(finished=95,coverage=90,stray=-10,success=85,components=80)
                    if kind in ("open","box","mixed"):
                        gates.update(exact=90)
                    if kind in ("box","mixed"):
                        gates.update(closed_equal=95)
                    if kind=="detail":
                        gates.update(old_gain=50,local_gain=30)
                    if kind=="empty":
                        gates=dict(untouched=90)
                if mode=="exchange":
                    gates=dict(donor=80,loss=40)
                if mode=="erase":
                    gates=dict(loss=40)
                meta=dict(model=tag[0],seed=int(tag[-1]),salt=salt,
                          style=kind if mode=="normal" else kind+"_"+mode)
                gen=np.random.default_rng(33853+salt)
                n=N//2
                sample=gen.multinomial(n,np.full(n,1/n),size=2000)
                pct={}
                for stat,v in scores.items():
                    values=v.double().numpy().reshape(2,n).mean(0)
                    mean=pct[stat]=float(100*values.mean())
                    low,high=np.percentile((sample @ values)*100/n,[2.5,97.5])
                    intervals.append(dict(**meta,key=stat,percent=mean,low=low,high=high))
                failed=[k for k,b in gates.items() if (pct[k]<b if b>=0 else pct[k]>-b)]
                touches,ticks=amounts[mode]
                rows.append(dict(**meta,**pct,touches=touches,steps=ticks,
                                 failed="|".join(failed),passed=int(not failed)))
        print(tag,[(r["style"],r["failed"]) for r in rows if r["model"]==tag[0] and
              r["seed"]==int(tag[-1]) and r["failed"]],flush=True)
    csv_rows(root/"per_panel.csv",rows)
    csv_rows(root/"intervals.csv",intervals)


if __name__=="__main__":
    report()
