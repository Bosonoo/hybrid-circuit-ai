"""Audit complete executions, including pressure edges and missed deadlines."""
from collections import Counter
from pathlib import Path
from hashlib import sha256
from statistics import median
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import numpy as np
import report
from porthole_run import examples,LIMIT
from porthole_practice import FIXTURE


def validate(tape,trial):
    assert tape.dtype==np.float32 and tape.shape==(trial["ticks"],3) and len(tape)<=LIMIT
    assert sha256(tape.tobytes()).hexdigest()==trial["trial"] and np.isfinite(tape).all()
    assert np.linalg.norm(tape[:,:2],axis=1).max()<=6.00001
    assert tape[:,2].min()>=0 and tape[:,2].max()<=1
    down=up=0
    for n,p in enumerate(tape[:,2].tolist(),1):
        if not down and p>=.65:
            down=n
        if down and p<=.35:
            up=n
            break
    assert len(tape)==(up or LIMIT)
    assert down==trial["down"] and up==trial["up"] and trial["held"]==int(down and not up)
    assert not trial["correct"] or (up and trial["edits"]==1 and not trial["misses"] and trial["landed"])


def table(rows):
    assert all(r["label"]==rows[0]["label"] for r in rows)
    n=len(rows)
    assert n==(156 if rows[0]["label"]=="held" else 26)
    both=sum(a["correct"] and b["correct"] for a,b in zip(rows[::2],rows[1::2],strict=True))
    result=dict(n=n,correct=sum(r["correct"] for r in rows),pairs=n//2,both=both,
                down=sum(bool(r["down"]) for r in rows),up=sum(bool(r["up"]) for r in rows),
                idle=sum(not r["down"] and not r["edits"] for r in rows),lost=sum(bool(r["cut"]) for r in rows),
                median_ticks=median(r["ticks"] for r in rows),total_ticks=sum(r["ticks"] for r in rows))
    for k in ("misses","held","pending","edits","early","send","first_choice","last_choice","landed",
              "peak_switches","swapped"):
        result[k]=sum(r[k] for r in rows)
    for key,value in (("side",1),("delay",16)):
        part=[r for r in rows if r[key]==value]
        result[key+"_n"]=len(part)
        result[key+"_correct"]=sum(r["correct"] for r in part)
    result["pass"]=bool(rows[0]["label"]=="held" and result["correct"]>=.95*n and both>=.95*(n//2)
                        and not result["held"] and result["correct"]-result["swapped"]>=.70*n)
    return result


def emit():
    totals=[]
    fits=[]
    all_rows=[]
    for kind in ("rc","gru"):
        for seed in (1,2,3):
            base=Path("v2porthole"+kind+str(seed))
            if not (report.DATA/base/"fit.json").exists():
                continue
            fit=report.read(base/"fit.json")
            assert fit["steps"]==800 and fit["batch"]==64 and fit["length"]==8 and fit["n"]==832
            assert fit["gap"]<=5.e-5 and kind==fit["kind"] and seed==fit["seed"]
            for log in fit["curve"]:
                fits.append(dict(seed=seed,kind=kind,count=fit["count"],shared=fit["shared"],
                                 gap=round(fit["gap"],9),seconds=round(fit["seconds"],5),
                                 weights=fit["weights"],data=fit["training"],**log))
            if not (report.DATA/base/"result.json").exists():
                continue
            doc=report.read(base/"result.json")
            assert doc["kind"]==kind and doc["seed"]==seed and doc["weights"]==fit["weights"]
            assert doc["steps"]==0 and not doc["desktop"] and doc["fixture"]==FIXTURE and doc["limit"]==LIMIT
            path=report.DATA/base/"paths.npz"
            assert doc["trajectories"]==sha256(path.read_bytes()).hexdigest()
            with np.load(path,allow_pickle=False) as archive:
                assert len(archive.files)==len(doc["results"])
                for i,(r,test) in enumerate(zip(doc["results"],examples(),strict=True)):
                    cat,layout,j,_,side,delay=test
                    assert (r["label"],r["layout"],r["query"],r["side"],r["delay"])==(cat,layout,j,side,delay)
                    validate(archive["arr_"+str(i)],r)
                    all_rows.append(dict(seed=seed,kind=kind,**r))
            for cat in ("held","standard","covered"):
                subset=[r for r in doc["results"] if r["label"]==cat]
                result=table(subset)
                totals.append(dict(seed=seed,kind=kind,group=cat,**result,seconds_all=round(doc["seconds"],4),
                                   weights=fit["weights"],trajectories=doc["trajectories"]))
                if cat=="held":
                    print(kind,seed,*(result[k] for k in ("first_choice","correct","both","held","lost","pass")))
    if totals:
        report.output("porthole_scores.csv",totals)
        report.output("porthole_trials.csv",all_rows)
    if fits:
        report.output("porthole_fits.csv",fits)


if __name__=="__main__":
    emit()
