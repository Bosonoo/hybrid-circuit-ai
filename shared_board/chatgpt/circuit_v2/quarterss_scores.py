"""Check each historical set, earlier replies and paired gate comparisons."""
from collections import defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from quarters_cases import (BRANCHES,STEPS,BATCH,LIMIT,TICKS,
                            held,exam,KEYS,alphabet)
from quarterss_train import ROUTES, source as training_source
from quarterss_run import source
from quarters_run import signature,digest,inputs,DECKS
from ribbon_port import SheetAlphabet
from scope_cases import KINDS
from scope_scores import one
from refrain_cases import simple


from quarters_scores import private,answer,summary,recall


def older(root,tag,mode,sha,codec):
    p=root/"earlier.json"
    doc=report.read(p)
    src=(report.DATA/root/"earlier.private").read_bytes()
    assert sha256(src).hexdigest()==doc["source"]
    assert doc["script"]==digest(Path(__file__).with_name("freshink_run.py"))
    proof=doc["proof"]
    assert proof["sha256"]==sha
    meta=dict(plan=dict(config=dict(alphabet=proof["alphabet"])),progress=[dict(sha256=sha)])
    res,haz=one(json.loads(src),tag,meta,codec)
    assert res==doc["scope"] and sorted(haz)==[tuple(x) for x in doc["hazard"]]
    prev=Path("v2spindleafter"+mode+tag)
    prior=report.read(prev/"earlier.json")
    assert doc["proof"]["parent"]==prior["proof"]["sha256"]
    oldsrc=(report.DATA/prev/"earlier.private").read_bytes()
    assert sha256(oldsrc).hexdigest()==prior["source"]
    meta["progress"][-1]["sha256"]=prior["proof"]["sha256"]
    score,risk=one(json.loads(oldsrc),tag,meta,codec)
    assert score==prior["scope"] and sorted(risk)==[tuple(x) for x in prior["hazard"]]
    r=doc["carry"]
    baseline=prior["carry"]
    assert baseline["test"]==r["test"] and baseline["noise"]==r["noise"]
    assert len(r["rows"])==len(r["control"])==len(baseline["rows"])==12
    assert all(abs(g["delta"])<1e-5 for g in r["control"])
    old=sum(a["exact"] for b in baseline["rows"] for a in b["answers"])
    current=sum(a["exact"] for x in r["rows"] for a in x["answers"])
    pairs=sum(int(all(a["exact"] for a in x["answers"])) for x in r["rows"])
    held=all((res[k]-score[k])*100>=-2*32 for k in KINDS)
    retained=(held and res["unsafe"]<=score["unsafe"] and (current-old)*100>=-2*24
              and (res["correct"]-score["correct"])*100>=-2*384)
    return dict(mode=mode,**res,old=score["correct"],old_risk=score["unsafe"],retained=retained,
                old_recall=old,recall=current,pairs=pairs,seconds=doc["seconds"],weights=sha,
                **{"old_"+k:score[k] for k in KINDS})



def check_fit(seed,tables):
    path=Path("v2quarterssfit"+str(seed))
    if not (report.DATA/path/"settings.json").exists():
        return None
    cfg=report.read(path/"settings.json")
    assert cfg["code"]==training_source() and cfg["seed"]==seed and cfg["test"]==exam()
    assert cfg["steps"]==STEPS and cfg["batch"]==BATCH and cfg["ticks"]==TICKS
    material=Path("v2quartersdata"+str(seed))
    data=report.read(material/"settings.json")
    assert cfg["sha256"]==data["sha256"]==digest(report.DATA/material/"stream.u16")
    assert data["test"]==exam() and data["course"]==cfg["courses"]
    for k in ROUTES:
        base=report.read(Path("v2spindleafterbare"+k+str(seed))/"settings.json")
        assert cfg["old"][k]==base["origin"] and cfg["active"]==65536
        eq=cfg["identical"][k]
        assert eq["logits"] and eq["frozen"] and eq["grad"]>0 and math.isfinite(eq["grad"])
        tables["settings"].append(dict(seed=seed,route=k,total=cfg["old"][k]["count"],
            active=cfg["active"],drive=cfg["drive"][k],
            first=eq["loss"],rate_grad=eq["grad"],
            test=exam(),start=cfg["old"][k]["sha256"],course=data["course"],inputs=data["sha256"],
            maxtrain=data["widest"],maxheld=data["largest"],digest=signature(cfg),
            steps=STEPS,batch=BATCH,ticks=TICKS,clip=cfg["clip"],rate=cfg["rate"],
            warm=cfg["warm"],decay=cfg["decay"],engine=cfg["engine"],device=cfg["device"],**cfg["code"]))
    if not (report.DATA/path/"result.json").exists():
        return None
    result=report.read(path/"result.json")
    repeat=report.read(path/"restart.json")
    assert repeat["config"]==result["config"]==signature(cfg) and repeat["same"]
    assert repeat["updates"]==[101,110] and digest(report.DATA/path/"restart.json")==result["restart"]
    rows=result["rows"]
    assert len(rows)==result["steps"]==STEPS and repeat["scores"]==signature(rows[100:110])
    for j,k in enumerate(ROUTES):
        assert result["weights"][k]==digest(report.DATA/path/(k+".f32"))
        loss=hits=n=0.
        for step,d in enumerate(rows,1):
            value,grad,right=d["scores"][j]
            assert math.isfinite(value+grad) and min(grad,value)>=0 and d["update"]==step
            assert 0<=right<=d["answers"] and d["width"]<=TICKS
            loss+=value*d["answers"]
            hits+=right
            n+=d["answers"]
            tables["updates_"+str(seed)].append(dict(route=k,seed=seed,step=step,
                     loss=value,grad=grad,correct=int(right),answers=d["answers"],
                     width=d["width"],rate=d["rate"]))
        tables["fits"].append(dict(seed=seed,route=k,updates=STEPS,instructions=BATCH*STEPS,
                 correct=int(hits),n=int(n),mean=loss/n,seconds_shared=result["seconds"],
                 peak=result["peak"],memory=result["memory"],steps_repeated=10,
                 proof=repeat["final"],drive=result["weights"][k],final=result["final"][k],config=signature(cfg)))
    return result


def panel(folder,site,cfg,meta,tables,codec,mask):
    note,examples=private(folder,site,cfg)
    d=note["detail"]
    assert d["restart"] and d["repeated"]==192 and d["contrast"]<1.e-5
    tables["checks"].append(dict(**meta,seconds=note["seconds"],before=d["before"],
           receipt=note["private"],contrast=d["contrast"],restart=d["repeated"]))
    panels={}
    for path in ("live","reset"):
        scores=[]
        for i,(row,trial) in enumerate(zip(examples[path],held(),strict=True)):
            a=answer(row,trial["truth"],codec,mask)
            w=simple(row["text"])
            detail=dict(**meta,site=site,memory=path,index=i//4,branch=trial["branch"],
                        main=trial["main"],asked=trial["read"],delay=trial["delay"],**a,
                        offered=int(a["end"] and simple(trial["alternative"])==w),
                        original=int(a["end"] and simple(trial["old"])==w))
            scores.append(detail)
        tables["details_"+str(meta["seed"])].extend(scores)
        panels[path]=summary(scores)
        tables["histories"].append(dict(**meta,site=site,memory=path,**panels[path]))
    return panels


def emit():
    if not any(report.DATA.glob("v2quarterss*/settings.json")):
        return
    doc=report.read(Path("v2rollcallpool/sources.json"))
    codec=alphabet(report.DATA)
    mask=SheetAlphabet(report.DATA/"v2books/edition1/alphabet.json").mask
    tables=defaultdict(list)
    for seed in (1,2,3):
        fit=check_fit(seed,tables)
        for k in ROUTES:
            tag=k+str(seed)
            orig=report.read(Path("v2spindleafterbare"+tag)/"settings.json")["origin"]
            tests={}
            for stage in ("prior","tuned"):
                route=stage+k
                sub=Path("v2quarterss"+route+str(seed))
                if not (report.DATA/sub/"settings.json").exists():
                    continue
                cfg=report.read(sub/"settings.json")
                meta=dict(route=route,seed=seed)
                assert cfg["test"]==exam() and cfg["pool"]==signature(doc["pool"])
                assert cfg["code"]==source() and cfg["seed"]==seed and cfg["arm"]==route
                expected=orig
                if stage=="tuned":
                    assert fit is not None
                    expected=dict(orig,sha256=fit["final"][k],parent=orig["sha256"],
                        drive=fit["weights"][k],final=fit["final"][k],fit=fit["config"])
                assert expected==cfg["origin"]
                tables["evaluators"].append(dict(**meta,**cfg["code"],digest=signature(cfg),
                          weights=expected["sha256"],pool=cfg["pool"]))
                if not (report.DATA/sub/"main.json").is_file():
                    continue
                tests[stage]=panel(sub,"main",cfg,meta,tables,codec,mask)
                if not (report.DATA/sub/"questions.json").is_file():
                    continue
                known=recall(sub,cfg,meta,tables,codec,mask,doc["pool"])
                if not (report.DATA/sub/"earlier.json").is_file():
                    continue
                assert stage=="tuned" and report.read(sub/"earlier.json")["proof"]==expected
                hist=older(sub,tag,"bare",expected["sha256"],codec)
                tables["previous"].append(dict(**meta,**hist))
                if "prior" in tests:
                    x=tests["tuned"]
                    y=tests["prior"]
                    tables["decisions"].append(dict(**meta,prior=y["live"]["all_four"],
                          complete=x["live"]["all_four"],reset=x["reset"]["all_four"],
                          retained=hist["retained"],**known,
                          passed=int(x["live"]["through"] and hist["retained"] and min(known.values())==3)))
    print("QUARTERSS",len(tables["fits"]),"fits",len(tables["decisions"]),"decisions")
    for k,v in tables.items():
        if v:
            report.output("quarterss_"+k+".csv",v)


if __name__=="__main__":
    emit()
