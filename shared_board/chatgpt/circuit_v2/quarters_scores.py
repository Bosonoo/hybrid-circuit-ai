"""Check each historical set, earlier replies and paired gate comparisons."""
from collections import defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from quarters_cases import (BRANCHES,ROUTES,PLANS,STEPS,BATCH,LIMIT,TICKS,
                            held,exam,KEYS,alphabet)
from quarters_train import source as training_source
from quarters_run import source,signature,digest,inputs,DECKS
from ribbon_port import SheetAlphabet
from scope_cases import KINDS
from scope_scores import one
from refrain_cases import simple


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
    assert doc["proof"]["sha256"]==prior["proof"]["sha256"]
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
    path=Path("v2quartersfit"+str(seed))
    if not (report.DATA/path/"settings.json").exists():
        return None
    cfg=report.read(path/"settings.json")
    assert cfg["code"]==training_source() and cfg["seed"]==seed and cfg["test"]==exam()
    assert cfg["steps"]==STEPS and cfg["batch"]==BATCH and cfg["ticks"]==TICKS
    material=Path("v2quartersdata"+str(seed))
    data=report.read(material/"settings.json")
    assert cfg["sha256"]==data["sha256"]==digest(report.DATA/material/"stream.u16")
    assert data["test"]==exam() and data["course"]==cfg["courses"]
    base=report.read(Path("v2spindleafteronceballadlarge"+str(seed))/"settings.json")
    assert cfg["weights"]==base["origin"]["sha256"]
    assert cfg["panel"]==cfg["links"]==6144
    for k in ROUTES:
        eq=cfg["identical"][k]
        assert eq["logits"] and eq["bank"] and all(v>0 and math.isfinite(v) for v in eq["grad"])
        tables["settings"].append(dict(seed=seed,route=k,total=cfg["all"][k],
            active=cfg["active"][k],effective=cfg["effective"][k],prior=cfg["old"],
            first=eq["loss"],rate_grad=eq["grad"][0],extra_grad=eq["grad"][1] if k!="row" else "",
            test=exam(),start=cfg["weights"],course=data["course"],inputs=data["sha256"],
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
                 proof=repeat["final"],bank=result["weights"][k],config=signature(cfg)))
    return result


def private(folder,site,cfg):
    note=report.read(folder/(site+".json"))
    assert note["settings"]==signature(cfg) and note["seconds"]>0
    raw=(report.DATA/folder/(site+".private")).read_bytes()
    assert sha256(raw).hexdigest()==note["private"]
    return note,json.loads(raw)


def answer(v,correct,codec,mask):
    ids=v["ids"]
    assert len(ids)<=LIMIT and all(8<=q<len(mask) and mask[q] for q in ids)
    assert codec.decode([q-8 for q in ids])==v["text"]
    assert v["reason"]==("limit" if len(ids)==LIMIT else "end")
    assert 0<=v["blocked"]<=min(LIMIT,len(ids)+1)
    ended=v["reason"]=="end"
    return dict(correct=int(ended and simple(v["text"])==simple(correct)),
                spelling=int(ended and v["text"]==correct),end=int(ended),
                empty=int(not v["text"].strip()),blocked=v["blocked"],
                first=int(bool(ids) and ids[0]==codec.encode(correct).ids[0]+8),length=len(ids))


def summary(rows):
    assert len(rows)==192
    counts={k:sum(q["correct"] for q in rows if q["branch"]==k) for k in BRANCHES}
    complete=sum(all(z["correct"] for z in rows[j:j+4]) for j in range(0,len(rows),4))
    same=sum(all(z["correct"] for z in rows[j:j+3]) for j in range(0,len(rows),4))
    extra={k:sum(q["correct"] for q in rows if q["main"]==k) for k in KEYS}
    values={k:sum(q[k] for q in rows) for k in ("correct","spelling","end","empty","blocked","first")}
    return dict(**counts,**extra,**values,all_four=complete,three=same,
                before=sum(q["correct"] for q in rows if q["delay"]<2),
                after=sum(q["correct"] for q in rows if q["delay"]>=2),
                offered=sum(q["offered"] for q in rows if q["branch"] in ("discussion","imagined")),
                through=int(min(counts.values())>=40 and complete>=32))


def panel(folder,site,cfg,meta,tables,codec,mask):
    note,examples=private(folder,site,cfg)
    d=note["detail"]
    assert d["restart"] and d["repeated"]==192 and d["contrast"]<1.e-5 and d["site"]==site
    assert d["writes"]>0 and all(0<=x<=1. for x in d["full"]+d["mean"])
    tables["checks"].append(dict(**meta,site=site,seconds=note["seconds"],before=d["before"],
            retained=d["rolling"],receipt=note["private"],writes=d["writes"],
            contrast=d["contrast"],restart=d["repeated"],
            **{field+str(i):q for field in ("mean","full") for i,q in enumerate(d[field])}))
    panels={}
    for path in ("live","erased"):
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
    return panels,d["rolling"]


def recall(folder,cfg,meta,tables,codec,mask,pool):
    note,records=private(folder,"questions",cfg)
    assert note["detail"]["n"]==len(records)==36
    earlier=None
    if meta["route"]=="parent":
        p=Path("v2rollcallafteronceballadlarge"+str(meta["seed"]))
        info=report.read(p/"result.json")
        raw=(report.DATA/p/"rows.private").read_bytes()
        assert sha256(raw).hexdigest()==info["private"]
        earlier=json.loads(raw)
    gates={}
    for deck in DECKS:
        wins=[]
        for key in KEYS:
            cases=inputs(pool,deck,key)
            part={}
            for event in ("now","user","reset"):
                rows=[]
                for form in (0,1):
                    ref=deck+"_"+key+str(form)+"_"+event
                    for j,(known,result) in enumerate(zip(cases,records[ref],strict=True)):
                        if earlier is not None:
                            assert earlier[ref][j]["greedy"]==result
                        rows.append(answer(result,known["expected"],codec,mask))
                assert len(rows)==24
                summary={k:sum(r[k] for r in rows) for k in rows[0]}
                tables["recall"].append(dict(**meta,deck=deck,role=key,event=event,n=len(rows),
                                           **summary,receipt=note["private"]))
                part[event]=summary["correct"]
            wins.append(int(min(part["now"],part["user"])>=20 and part["reset"]<=1))
        gates[deck]=sum(wins)
    return gates


def ruling(site,panels,retained,questions):
    value=panels[site]["live"]
    all_ok=value["all_four"]
    drop=all_ok-panels[site]["erased"]["all_four"]
    gain=all_ok-max(panels[k]["live"]["all_four"] for k in ("row","common"))
    return dict(complete=all_ok,gain=gain,added=all_ok-panels["parent"]["live"]["all_four"],
                hit=value["through"],above=int(gain>=5),erasure=drop,loss=int(drop>=10),
                original=questions["original"],fresh=questions["fresh"],retained=int(retained),
                passed=int(value["through"] and gain>=5 and retained and min(questions.values())==3))


def emit():
    path=Path("v2rollcallpool/sources.json")
    if not (report.DATA/path).exists() or not any(report.DATA.glob("v2quarters*/main.json")):
        return
    doc=report.read(path)
    codec=alphabet(report.DATA)
    mask=SheetAlphabet(report.DATA/"v2books/edition1/alphabet.json").mask
    tables=defaultdict(list)
    for seed in (1,2,3):
        fit=check_fit(seed,tables)
        panels={}
        retention={}
        known={}
        trace=set()
        old=report.read(Path("v2spindleafteronceballadlarge"+str(seed))/"settings.json")
        for route in PLANS:
            sub=Path("v2quarters"+route+str(seed))
            if not (report.DATA/sub/"settings.json").exists():
                continue
            cfg=report.read(sub/"settings.json")
            meta=dict(route=route,seed=seed)
            assert cfg["test"]==exam() and cfg["pool"]==signature(doc["pool"])
            assert cfg["code"]==source() and cfg["seed"]==seed and cfg["arm"]==route
            expected=old["origin"]
            if route!="parent":
                assert fit is not None
                expected=dict(expected,route=route,bank=fit["weights"][route],fit=fit["config"])
            assert expected==cfg["origin"]
            tables["evaluators"].append(dict(**meta,**cfg["code"],digest=signature(cfg),pool=cfg["pool"]))
            for site in (("main","cut") if route=="near" else ("main",)):
                if not (report.DATA/sub/(site+".json")).is_file():
                    continue
                values,rolling=panel(sub,site,cfg,meta,tables,codec,mask)
                trace.add(rolling)
                panels[route if site=="main" else site]=values
            if (report.DATA/sub/"questions.json").is_file():
                known[route]=recall(sub,cfg,meta,tables,codec,mask,doc["pool"])
            if (report.DATA/sub/"earlier.json").is_file():
                assert report.read(sub/"earlier.json")["proof"]==expected
                hist=older(sub,"balladlarge"+str(seed),"once",expected["sha256"],codec)
                tables["previous"].append(dict(**meta,**hist,learned_bank=expected["bank"]))
                retention[route]=hist["retained"]
        assert len(trace)<=1
        for key in ("four","near"):
            if not all(k in panels for k in ("parent","row","common",key)):
                continue
            if key not in retention or key not in known:
                continue
            result=ruling(key,panels,retention[key],known[key])
            if key=="near":
                if "cut" not in panels:
                    continue
                result["change_cut"]=result["complete"]-panels["cut"]["live"]["all_four"]
            else:
                result["change_cut"]=""
            tables["decisions"].append(dict(seed=seed,route=key,**result))
    print("QUARTERS",len(tables["fits"]),"trained variants",len(tables["histories"]),"panels",
                         len(tables["decisions"]),"decisions")
    for k,rows in tables.items():
        if rows:
            report.output("quarters_"+k+".csv",rows)


if __name__=="__main__":
    emit()
