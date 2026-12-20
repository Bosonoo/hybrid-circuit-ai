"""Compare learning and earlier abilities. Never publish the private words or model."""
from collections import defaultdict
from pathlib import Path
import json
import math
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import report
from book_train import signature,digest
from quarters_cases import (BATCH,STEPS,exam,held,alphabet)
from quarters_scores import answer,private,summary,recall
from quarterss_scores import older
from ribbon_port import SheetAlphabet
from refrain_cases import simple
from tidemark_cases import material
from weft_train import B,TYPES,WORDS,P,C,N,WIDTH,FAMILIES,source as checkpoint_source
from weft_run import source,LENGTH


def fits(seed,family,origin,data,t):
    path=Path("v2weftfit"+family+str(seed))
    if not (report.DATA/path/"settings.json").exists():
        return None
    cfg=report.read(path/"settings.json")
    assert cfg["code"]==checkpoint_source() and cfg["seed"]==seed and cfg["family"]==family
    assert cfg["test"]==exam() and cfg["old"]==origin and cfg["course"]==signature(data)
    assert cfg["active"]==50889 and (cfg["slots"],cfg["trace"],cfg["width"])==(WORDS,N,WIDTH)
    assert cfg["steps"]==STEPS and cfg["batch"]==B and tuple(cfg["names"])==TYPES
    base=dict(family=family,seed=seed)
    for k in TYPES:
        g=cfg["identical"][k]
        assert g["neutral"] and all(math.isfinite(v) and v>0 for v in g["grad"])
        t["settings"].append(dict(**base,kind=k,body=origin["sha256"],count=origin["count"],
             active=cfg["active"],initial=cfg["initial"],write_grad=g["grad"][0],read_grad=g["grad"][1],
             first=g["loss"],assignment=int(k in ("shown","paired")),feedback=int(k in ("settle","paired")),
             coefficient=cfg["teacher"],course=cfg["course"],config=signature(cfg),test=cfg["test"],
             steps=cfg["steps"],batch=cfg["batch"],regular=cfg["regular"],device=cfg["device"],
             engine=cfg["engine"],limit=cfg["pulse"],gain=cfg["gain"],peak=cfg["rate"],warm=cfg["warm"],
             clip=cfg["clip"],decay=cfg["decay"],state=N*WIDTH+WORDS*P*C+7,**cfg["code"]))
    if not (report.DATA/path/"result.json").exists():
        return None
    doc=report.read(path/"result.json")
    restart=report.read(path/"restart.json")
    assert restart["config"]==doc["config"]==signature(cfg)
    assert doc["frozen"] and restart["same"] and restart["updates"]==[101,110]
    assert doc["restart"]==digest(report.DATA/path/"restart.json")
    rows=doc["rows"]
    assert len(rows)==STEPS and restart["scores"]==signature(rows[100:110])
    assert sum(r["markers"] for r in rows)==data["changes"]
    assert sum(r["answers"] for r in rows)==data["targets"]
    for j,k in enumerate(TYPES):
        assert doc["weights"][k]==digest(report.DATA/path/(k+".f32"))
        proxy=0
        for u,r in enumerate(rows,1):
            loss,emit,ready,neutral,teach,answer_count,grad=r["scores"][j]
            assert r["update"]==u and len(r["scores"])==4 and 0<=answer_count<=BATCH
            assert all(math.isfinite(x) for x in r["scores"][j])
            t["steps_"+family+str(seed)].append(dict(**base,kind=k,step=u,lrate=r["rate"],
               loss=loss,emit=emit,ready=ready,neutral=neutral,extra=teach,gradient=grad,
               proxy=int(answer_count),letters=r["answers"],marks=r["markers"]))
            proxy+=int(answer_count)
        t["fits"].append(dict(**base,kind=k,config=signature(cfg),weights=doc["weights"][k],
               proxy=proxy,steps=doc["steps"],cases=STEPS*BATCH,proof=restart["final"],
               repeated=10,seconds_shared=doc["seconds"],peak=doc["peak"],memory=doc["memory"]))
    return doc


def grade_panel(folder,site,cfg,meta,t,codec,mask,novel):
    note,cases=private(folder,site,cfg)
    d=note["detail"]
    rows0=novel if site=="draft" else list(held())
    assert len(rows0)==d["n"]==len(d["contact"])
    assert d["repeated"]==(192 if site=="main" else 0)
    assert set(cases)==({"live","erased"} if site=="main" else {"live"})
    panels={}
    for path,answers in cases.items():
        scores=[]
        for i,(row,item,contact) in enumerate(zip(rows0,answers,d["contact"],strict=True)):
            a=answer(item,row["truth"],codec,mask)
            assert 0<=contact["route"]<4 and 0.<=contact["prob"]<=1.
            if site!="draft":
                detail=dict(index=i//4,branch=row["branch"],main=row["main"],asked=row["read"],
                        delay=row["delay"],offered=int(a["end"] and simple(row["alternative"])==simple(item["text"])))
            else:
                detail=dict(index=i//8,branch=row["branch"],main=row["kind"],asked=row["kind"],
                            delay=-1,offered=-1)
            scores.append(dict(**meta,mode=site,memory=path,**detail,**a,
                        active=contact["fired"],size=contact["magnitude"],channel=contact["route"],
                        read=contact["prob"],idle=contact["idle"]))
        t["details_"+meta["family"]+str(meta["seed"])].extend(scores)
        fired=sum(z["active"] for z in scores)
        tag=dict(**meta,mode=site,memory=path,n=len(rows0),active=fired,replay=d["repeated"],
                 hidden=d["before"],body_state=d["underlying"],seconds_shared=note["seconds"],receipt=note["private"])
        if site=="draft":
            ok=lambda r:r["correct"]
            complete=sum(all(map(ok,scores[i:i+8])) for i in range(0,len(scores),8))
            count=dict(correct=sum(map(ok,scores)),all_eight=complete,**{
                k:sum(ok(s) for s in scores if s["main"]==k) for k in ("name","job","initial","next")})
            t["unfinished"].append(dict(**tag,**count))
        else:
            count=summary(scores)
            t["histories"].append(dict(**tag,**count))
        panels[path]=count
    return panels,d["underlying"]


def reductions(t,tests):
    for (family,seed,k),x in tests.items():
        if "main" not in x:
            continue
        live=x["main"]["live"]
        score=live["all_four"]
        prior=x["main"]["erased"]
        extra=score-prior["all_four"]
        meta=dict(family=family,seed=seed,kind=k)
        if all(j in x for j in ("previous","questions","draft")):
            kept=x["previous"]["retained"]
            q=x["questions"]
            t["decisions"].append(dict(**meta,correct=live["correct"],complete=score,
                parent=prior["all_four"],erasure=extra,old=kept,**q,unfinished=x["draft"]["live"]["all_eight"],
                passed=int(live["through"] and extra>=10 and kept and min(q.values())==3)))
        if k in ("settle","paired") and "cut" in x:
            ref="single" if k=="settle" else "shown"
            parent=tests.get((family,seed,ref),{})
            if "main" in parent:
                matched=parent["main"]["live"]["all_four"]
                cut=x["cut"]["live"]["all_four"]
                t["cycles"].append(dict(**meta,score=score,cut=cut,matched=matched,
                      gain=score-max(cut,matched),passed=int(score-max(cut,matched)>=5)))
        if k in ("shown","paired"):
            ref="single" if k=="shown" else "settle"
            parent=tests.get((family,seed,ref),{})
            if "main" in parent:
                other=parent["main"]["live"]["all_four"]
                t["teaching"].append(dict(**meta,score=score,plain=other,
                       gain=score-other,passed=int(score-other>=5)))


def emit():
    if not any(report.DATA.glob("v2weftdata*/settings.json")):
        return
    cases,key=material(report.DATA)
    vocab=report.read(Path("v2rollcallpool/sources.json"))
    codec=alphabet(report.DATA)
    mask=SheetAlphabet(report.DATA/"v2books/edition1/alphabet.json").mask
    t=defaultdict(list)
    tests={}
    for seed in (1,2,3):
        folder=Path("v2weftdata"+str(seed))
        if not (report.DATA/folder/"settings.json").exists():
            continue
        data=report.read(folder/"settings.json")
        assert data["seed"]==seed and data["held"]==exam()
        assert data["engine"]==digest(Path(__file__).with_name("weft_cases.py"))
        for k,v in data["hashes"].items():
            assert v==digest(report.DATA/folder/(k+".npy"))
        if not (report.DATA/folder/"audit.json").exists():
            continue
        audit=report.read(folder/"audit.json")
        assert audit["audit"]==digest(Path(__file__).with_name("weft_audit.py"))
        assert audit["data"]==signature(data)
        assert data["parent"]==report.read(Path("v2quartersdata"+str(seed))/"settings.json")["course"]
        t["practice"].append(dict(**audit,course=data["parent"],alphabet=data["alphabet"],
            contacts=data["targets"],neutral=data["neutral"],distinct=data["neutral_unique"],**data["hashes"]))
        for family in FAMILIES:
            name=family+str(seed)
            prior=report.read(Path("v2spindleafterbare"+name)/"settings.json")["origin"]
            fit=fits(seed,family,prior,data,t)
            if fit is None:
                continue
            traces=set()
            baseline=set()
            for k in TYPES:
                a=Path("v2weft"+k+name)
                if not (report.DATA/a/"settings.json").exists():
                    continue
                cfg=report.read(a/"settings.json")
                assert cfg["code"]==source() and cfg["pool"]==signature(vocab["pool"])
                assert cfg["extra"]==key and cfg["test"]==exam() and cfg["family"]==family
                assert cfg["arm"]==k and cfg["seed"]==seed and cfg["limit"]==LENGTH and cfg["cpu"]
                info=cfg["origin"]
                assert info["parent"]==prior["sha256"] and info["drive"]==fit["weights"][k]
                assert info["kind"]==k and info["fit"]==fit["config"] and info["model"]==name
                meta=dict(family=family,seed=seed,kind=k)
                t["evaluators"].append(dict(**meta,config=signature(cfg),weights=info["sha256"],**cfg["code"]))
                x={}
                tests[family,seed,k]=x
                for site in ("main","cut","draft"):
                    if not (report.DATA/a/(site+".json")).exists():
                        continue
                    x[site],core=grade_panel(a,site,cfg,meta,t,codec,mask,cases["unfinished"])
                    if site!="draft":
                        traces.add(core)
                    if site=="main":
                        baseline.add(signature(x[site]["erased"]))
                if (report.DATA/a/"questions.json").is_file():
                    x["questions"]=recall(a,cfg,dict(route=k,seed=seed,family=family),t,
                                         codec,mask,vocab["pool"])
                if (report.DATA/a/"earlier.json").is_file():
                    assert report.read(a/"earlier.json")["proof"]==info
                    x["previous"]=older(a,name,"bare",info["sha256"],codec)
                    t["previous"].append(dict(**meta,**x["previous"]))
            assert len(traces)<=1 and len(baseline)<=1
    reductions(t,tests)
    print("WEFT",len(t["fits"]),"fits",len(t["histories"]),"panels",len(t["decisions"]),"decisions")
    for k,v in t.items():
        if v:
            report.output("weft_"+k+".csv",v)


if __name__=="__main__":
    emit()
