"""Checks for the visual keyboard. The earlier long POSTMARK stays separate."""
import json
import sys
from hashlib import sha256
from pathlib import Path
from statistics import median
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np

from postmark_cases import LIMIT,visits
from postmark_fresh import extra
from visitkeys import FIXTURE


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def check(x,r):
    assert x.shape==(r["ticks"],3) and 0<r["ticks"]<=LIMIT
    assert x.dtype==np.float32 and sha256(x.tobytes()).hexdigest()==r["trajectory"]
    assert np.isfinite(x).all() and (np.linalg.norm(x[:,:2],axis=1)<=6.00001).all()
    assert 0<=x[:,2].min()<=x[:,2].max()<=1
    first=0
    edges=[]
    down=False
    for i,p in enumerate(x[:,2].tolist(),1):
        if not down and p>=.65:
            down=True
            first=first or i
        elif down and p<=.35:
            down=False
            edges.append(i)
    assert first==r["first"] and down==r["down"] and int(np.any(x))==r["active"]
    assert r["edge_times"]==edges and len(edges)==r["released"]
    assert len(r["edit_times"])==r["edits"] and r["edits"]<=r["released"]
    if r["committed"]:
        assert edges and edges[-1]==len(x) and not down
    else:
        assert len(x)==LIMIT
    if r["full"]:
        assert r["exact"] and r["committed"] and not r["wrong_edit"] and not r["early"]
        assert r["edits"]==3 and len(edges)==4+int(r["drop"]) and not (down or r["misses"] or r["waiting"])
        assert [s+r["delay"] for s in edges[r["drop"]:-1]]==r["edit_times"]
        if not r["arm"].startswith("timer"):
            assert all(a<b for a,b in zip(r["edit_times"],edges[1+r["drop"]:],strict=True))


def summary(block,arm):
    assert all(r["arm"]==arm for r in block) and len(block)==32
    fields="active down misses committed full released edits early waiting exact altered offtarget wrong_edit inhibited echo_veto pause overlap"
    totals={s:sum(r[s] for r in block) for s in fields.split()}
    count=lambda p:sum(p(r) for r in block)
    totals.update(n=32,repeated=count(lambda r:8<=r["index"]<16 and r["full"]) if arm!="new" else "",
                  changed_pairs=sum(a["full"]*b["full"] for a,b in zip(block[::2],block[1::2],strict=True)),
                  goal=count(lambda r:r["goal"]==3),median_ticks=median(r["ticks"] for r in block),
                  wrong_send=count(lambda r:r["committed"] and not r["exact"]),
                  timeout=count(lambda r:r["failure"]=="timeout"),all_ticks=sum(r["ticks"] for r in block))
    return totals


def read_run(folder,seed,kind,edition,fit,name):
    import report
    fresh=name=="fresh"
    doc=report.read(folder/(name+".json"))
    assert doc["fixture"]==FIXTURE and doc["optics"]==fit["weights"]
    assert (doc["kind"],doc["seed"])==(kind,seed)
    if not fresh:
        assert doc["limit"]==LIMIT and doc["updates"]==0 and doc["edition"]==edition
    key="fresh" if fresh else "paths"
    p=report.DATA/folder/(key+".npz")
    assert digest(p)==doc["actions"]
    base=dict(edition=edition.replace("postmark","keypost"),kind=kind,seed=seed)
    with np.load(p,allow_pickle=False) as z:
        assert len(z.files)==len(doc["results"])
        for j,(r,case) in enumerate(zip(doc["results"],extra() if fresh else visits(),strict=True)):
            arm,a,b,_,c,d,e=case
            assert (arm,a,b,c,d,e)==tuple(r[k] for k in ["arm","layout","index","side","delay","drop"])
            check(z["arr_"+str(j)],r)
    rows=[dict(base,**{k:v for k,v in r.items() if k not in ("edge_times","edit_times")},
               edges=" ".join(map(str,r["edge_times"])),effects=" ".join(map(str,r["edit_times"]))) for r in doc["results"]]
    for row,record in zip(rows,doc["results"],strict=True):
        row["overlap"]=sum(a>=b for a,b in zip(record["edit_times"],record["edge_times"][1+row["drop"]:]))
    panels=[]
    for arm in dict.fromkeys(r["arm"] for r in rows):
        scores=summary([r for r in rows if r["arm"]==arm],arm)
        panels.append(dict(base,arm=arm,**scores,weights=doc["weights"],actions=doc["actions"],
                           count=doc["count"],learned=doc["fitted"],seconds=round(doc["seconds"],4)))
    return panels,rows,doc


def emit():
    import report
    main=[]
    detail=[]
    optics=[]
    reads=[]
    pixels=[]
    gates=[]
    for edition in ("postmark","postmarkr"):
        label=edition.replace("postmark","keypost")
        for seed in (1,2,3):
            folder=Path("v2"+edition+"eye"+str(seed))
            if not (report.DATA/folder/"fit.json").exists():
                continue
            fit=report.read(folder/"fit.json")
            assert fit["seed"]==seed and fit["count"]==51979 and fit["gap"]<.002
            assert fit["n"]==4096 and fit["batch"]==96 and fit["updates"]==1500
            assert digest(report.DATA/folder/"steps.jsonl")==fit["steps"]
            if not (report.DATA/folder/"readings.json").exists():
                continue
            a=report.read(folder/"readings.json")
            assert a["fixture"]==FIXTURE and a["optics"]==fit["weights"]
            assert len(a["results"])==128
            total=[]
            for j in range(4):
                w=[r for r in a["results"] if r["length"]==j]
                assert sorted(r["index"] for r in w)==list(range(32))
                score={k:sum(r[k] for r in w) for k in ("cue","echo","cue_slots","echo_slots","cue_extra","echo_extra")}
                total.append(score)
                reads.append(dict(edition=label,seed=seed,length=j,n=32,**score))
                assert [r["cue"] for r in w]==[r["cue"] for r in a["results"] if r["length"]==0]
            visible=min(total[0]["cue"],total[-1]["echo"])>=31
            for row in fit["curve"]:
                optics.append(dict(edition=label,seed=seed,**row,steps=fit["steps"],training=fit["training"],
                                   weights=fit["weights"],parameters=fit["count"],seconds=round(fit["seconds"],3),gap=fit["gap"]))
            for kind in ("rc","gru"):
                cell=Path("v2"+edition+kind+str(seed))
                if not (report.DATA/cell/"result.json").exists():
                    continue
                bundle,rows,doc=read_run(cell,seed,kind,edition,fit,"result")
                main.extend(bundle)
                detail.extend(rows)
                sel={p["arm"]:p for p in bundle}
                target=[sel[a] for a in ("quick","late","retry","both")]
                positive=all(p["full"]>=31 and not p["down"] and not p["misses"] for p in target)
                safe=all(not (p["early"] or p["wrong_send"] or p["down"]) for p in target+[sel["covered"],sel["wrong"]])
                neg=not sel["covered"]["active"] and sel["wrong"]["altered"]==32 and not sel["wrong"]["committed"]
                transfer=""
                if (report.DATA/cell/"fresh.json").exists():
                    extra_panels,extra_rows,other=read_run(cell,seed,kind,edition,fit,"fresh")
                    assert edition=="postmarkr" and doc["weights"]==other["weights"]
                    main.extend(extra_panels)
                    detail.extend(extra_rows)
                    if not pixels:
                        pixels=other["pixels"]
                    assert other["pixels"]==pixels
                    test=extra_panels[0]
                    transfer=test["changed_pairs"]>=15 and not (test["early"] or test["wrong_send"] or test["down"])
                gates.append(dict(edition=label,kind=kind,seed=seed,optical=visible,positive=positive,quiet=safe,
                                  negatives=neg,confirmed=visible and positive and safe and neg,
                                  fresh_pairs=transfer))
                print(label,kind,seed,[p["full"] for p in target],gates[-1]["confirmed"],transfer)
    for key,rows in (("scores",main),("trials",detail),("readings",reads),("optics",optics),("gates",gates),("pixels",pixels)):
        if rows:
            report.output("keypost_"+key+".csv",rows)


if __name__=="__main__":
    emit()
