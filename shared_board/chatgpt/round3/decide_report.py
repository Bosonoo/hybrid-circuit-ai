"""R3PONDERR. Grade the public traces without any fitted weights."""
from pathlib import Path
import sys
import numpy as np
import torch
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from decide_exam import (CODE,TEST,DECKS,SALTS,BODIES,ARMS,TICKS,EVENTS,OUT,
                         ABC,SCALE,load,make)
from ponder_report import judge,panel,gates,unpack
from decide_fit import UPDATES,BATCH,FIT
from canvas_report import write


CONTRASTS=(("B","A"),("D","C"),("F","E"),("H","G"),
           ("C","A"),("D","B"),("G","E"),("H","F"),
           ("E","A"),("F","B"),("G","C"),("H","D"),
           ("H","A"),("I","H"),("I","J"),("J","H"))


def report():
    torch.set_num_threads(1)
    root=OUT/CODE
    tasks={(s,k):make(s,k) for s in SALTS for k in DECKS}
    for s in SALTS:
        u,v=tasks[s,"deep"],tasks[s,"phrasing"]
        assert torch.equal(u.key,v.key) and torch.equal(u.draw,v.draw)
        assert torch.equal(u.intro.pixels,v.intro.pixels)
    rows,intervals,comparisons,paired=[],[],[],[]
    order={}
    for tag in BODIES:
        doc=load(root/(tag+"_test.json"))
        assert tag==doc["tag"] and set(doc["models"])==set(ARMS)
        f,seed=tag[0],int(tag[-1])
        def info(arm):
            name=f+arm+str(seed)
            data=load(root/(name+"_fit.json"))
            assert data["tag"]==name and data["model"]==doc["models"][arm]
            assert data["practice"]["body"]==doc["body"] and data["seed"]==seed
            assert data["batch"]==BATCH and data["updates"]==UPDATES and data["histories"]==FIT
            assert sum(x["updates"] for x in data["curve"])==UPDATES
            return data
        fits=[info(a) for a in ARMS]
        for key in ("measured","order","input","effects"):
            assert len({k["practice"][key] for k in fits})==1
        assert len({k["initial"] for k in fits})==2
        for group in (fits[:4],fits[4:]):
            assert len({k["initial"] for k in group})==1
        prior=load(OUT/"R3PONDER"/(f+"P"+str(seed)+"_fit.json"))
        assert prior["initial"]==fits[0]["initial"]
        for key in ("body","input","measured","order"):
            assert prior["practice"][key]==fits[0]["practice"][key]
        practice=fits[0]["practice"]
        code=practice["order"],practice["input"]
        assert order.setdefault(seed,code)==code
        cases={(r["salt"],r["kind"]):r for r in doc["panels"]}
        assert set(cases)==set(tasks) and len(cases)==len(doc["panels"])
        for (s,k),w in tasks.items():
            rec=cases[s,k]
            assert rec["proof"]==w.proof() and len(rec["snapshot"])==2
            physical=unpack(rec["report"],(10,))
            assert physical[...,0].max()<=3 and physical[...,1:4].max()<32 and physical[...,4:].max()<6
            samples=np.random.default_rng(s+117).multinomial(TEST,np.full(TEST,1./TEST),size=2000)
            data={}
            for arm in ARMS:
                val=judge(w,physical,rec["responses"][arm])
                data[arm]=val
                meta=dict(model=f+arm,seed=seed,salt=s,style=k)
                outcome=panel(val,meta,samples,intervals)
                rows.append(dict(**outcome,**gates(outcome,arm)))
            for a,b in CONTRASTS:
                keys=("complete","individual","wrong","timeout","excess","delay","split","risk","fork_brier",
                      "log_loss","cosine","separation")
                d={name:data[a][name]-data[b][name] for name in keys}
                meta=dict(model=f,seed=seed,salt=s,style=k,first=a,second=b)
                comparisons.append(panel(d,meta,samples,paired))
        print(tag,"checked",flush=True)
    for name,table in (("per_panel",rows),("intervals",intervals),
                       ("differences",comparisons),("paired",paired)):
        write(root/(name+".csv"),table)


if __name__=="__main__":
    report()
