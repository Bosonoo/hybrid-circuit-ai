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
from weftr_train import B,TYPES,WORDS,P,C,N,WIDTH,FAMILIES,source as checkpoint_source
from weftr_run import source,LENGTH


from weft_scores import grade_panel,reductions
import weftr_exam
from weft_run import source as prior_code


def fits(seed,family,origin,data,t):
    path=Path("v2weftrfit"+family+str(seed))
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


def supplemental(t,family,seed,k,codec,mask,group):
    name=family+str(seed)
    p=Path("v2weftrnew"+group+k+name)
    if not (report.DATA/p/"test.json").exists():
        return None
    cfg=report.read(p/"settings.json")
    assert cfg["group"]==group and cfg["test"]==weftr_exam.audit() and cfg["code"]==source()
    assert cfg["family"]==family and cfg["arm"]==k and cfg["seed"]==seed and cfg["limit"]==LENGTH
    fit=Path(("v2weftfit" if group=="original" else "v2weftrfit")+name)
    raw=report.read(fit/"result.json")
    assert cfg["origin"]["drive"]==raw["weights"][k] and cfg["origin"]["fit"]==raw["config"]
    info,answers=private(p,"test",cfg)
    assert list(answers)==["live"] and len(answers["live"])==192
    meta=dict(family=family,seed=seed,kind=k,practice=group)
    rows=[]
    d=info["detail"]
    assert d["n"]==192 and d["repeated"]==0 and len(d["contact"])==192
    for i,(x,y,c) in enumerate(zip(weftr_exam.held(),answers["live"],d["contact"],strict=True)):
        z=answer(y,x["truth"],codec,mask)
        other=int(z["end"] and simple(x["alternative"])==simple(y["text"]))
        row=dict(**meta,branch=x["branch"],delay=x["delay"],offered=other,index=i//4,main=x["main"],
                 asked=x["read"],**z,active=c["fired"],read=c["prob"],route=c["route"])
        rows.append(row)
    t["new_details_"+name].extend(rows)
    stats=summary(rows)
    t["new"].append(dict(**meta,**stats,stimulus=cfg["test"],receipt=info["private"],
             model=cfg["origin"]["sha256"],active=sum(b["active"] for b in rows),seconds=info["seconds"],
             settings=signature(cfg),underlying=d["underlying"]))
    return stats,d["underlying"]


def contrast(t,tests,codec,mask,pool,extra):
    for meta in t["decisions"]:
        family=meta["family"]
        seed=meta["seed"]
        k=meta["kind"]
        tag=family,seed,k
        if tag not in extra:
            continue
        new,old=extra[tag]
        p=Path("v2weft"+k+family+str(seed))
        if not all((report.DATA/p/(w+".json")).exists() for w in ("main","questions")):
            continue
        ref=report.read(p/"settings.json")
        assert ref["code"]==prior_code() and ref["seed"]==seed and ref["arm"]==k
        prev=defaultdict(list)
        previous,stamp=grade_panel(p,"main",ref,dict(family=family,seed=seed,kind=k),prev,codec,mask,[])
        ids=dict(route=k,family=family,seed=seed)
        recall(p,ref,ids,prev,codec,mask,pool)
        def fresh(rows):
            chosen=[x for x in rows if all(x[a]==b for a,b in ids.items()) and x["deck"]=="fresh"
                    and x["event"]=="user"]
            assert len(chosen)==3
            return sum(x["correct"] for x in chosen)
        a=fresh(prev["recall"])
        b=fresh(t["recall"])
        y=tests[tag]["main"]["live"]
        assert stamp==next(x["body_state"] for x in t["histories"] if x["family"]==family and
                 x["seed"]==seed and x["kind"]==k and x["mode"]=="main" and x["memory"]=="live")
        orig=previous["live"]
        change=y["all_four"]-orig["all_four"]
        gain=change>=8 and b>=a
        t["contrast"].append(dict(**ids,earlier=orig["correct"],current=y["correct"],
            earlier_sets=orig["all_four"],current_sets=y["all_four"],added=change,
            earlier_fresh=a,current_fresh=b,variety=int(gain),old_novel=old["correct"],novel=new["correct"],
            prior_novel_sets=old["all_four"],novel_sets=new["all_four"],transfer=int(new["through"]),
            general=int(meta["passed"] and new["through"]),qualified=int(gain and meta["passed"] and new["through"])))


def emit():
    if not any(report.DATA.glob("v2weftrdata*/settings.json")):
        return
    cases,key=material(report.DATA)
    vocab=report.read(Path("v2rollcallpool/sources.json"))
    codec=alphabet(report.DATA)
    mask=SheetAlphabet(report.DATA/"v2books/edition1/alphabet.json").mask
    t=defaultdict(list)
    tests={}
    extra={}
    for seed in (1,2,3):
        folder=Path("v2weftrdata"+str(seed))
        if not (report.DATA/folder/"settings.json").exists():
            continue
        data=report.read(folder/"settings.json")
        assert data["seed"]==seed and data["held"]==exam()
        assert data["engine"]==digest(Path(__file__).with_name("weftr_cases.py"))
        for k,v in data["hashes"].items():
            assert v==digest(report.DATA/folder/(k+".npy"))
        if not (report.DATA/folder/"audit.json").exists():
            continue
        audit=report.read(folder/"audit.json")
        assert audit["audit"]==digest(Path(__file__).with_name("weftr_audit.py"))
        assert audit["data"]==signature(data)
        assert data["parent"]==report.read(Path("v2quartersdata"+str(seed))/"settings.json")["course"]
        old=report.read(Path("v2weftdata"+str(seed))/"settings.json")
        assert data["reference"]==signature(old) and old["hashes"]["target"]==data["hashes"]["target"]
        assert data["new"]==weftr_exam.audit() and data["changes"]==old["changes"]
        assert data["neutral"]==old["neutral"] and audit["codable"]==STEPS*BATCH
        t["practice"].append(dict(**audit,course=data["training"],parent=data["parent"],new=data["new"],
            queries=data["prompts"],original_contacts=data["former"],contacts_now=data["input_contacts"],alphabet=data["alphabet"],
            contacts=data["targets"],neutral=data["neutral"],distinct=data["neutral_unique"],**data["hashes"]))
        for family in FAMILIES:
            name=family+str(seed)
            for k in TYPES:
                older_deck=supplemental(t,family,seed,k,codec,mask,"original")
                newer_deck=supplemental(t,family,seed,k,codec,mask,"revised")
                if older_deck and newer_deck:
                    assert older_deck[1]==newer_deck[1]
                    extra[family,seed,k]=newer_deck[0],older_deck[0]
            prior=report.read(Path("v2spindleafterbare"+name)/"settings.json")["origin"]
            fit=fits(seed,family,prior,data,t)
            if fit is None:
                continue
            traces=set()
            baseline=set()
            for k in TYPES:
                a=Path("v2weftr"+k+name)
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
    contrast(t,tests,codec,mask,vocab["pool"],extra)
    print("WEFTR",len(t["fits"]),"fits",len(t["histories"]),"panels",len(t["decisions"]),"decisions")
    for k,v in t.items():
        if v:
            report.output("weftr_"+k+".csv",v)


if __name__=="__main__":
    emit()
