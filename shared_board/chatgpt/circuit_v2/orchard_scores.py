"""Recount both ORCHARD decks, their sources and their parents from private evidence."""
from collections import defaultdict
from pathlib import Path
from hashlib import sha256
import json
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from ribbon_port import SheetAlphabet
from orchard_fits import training,older
from orchard_run import VIEWS,ALL,EXTRA,ARMS,plan,digest,lock,mark,TASKS,TYPES,IDEAS,extra,assess,LIMIT,CAP,REPLIES
from orchard_match import SOURCES,code
from spindle_scores import recount as prior,paired,verdict
from spindle_match import statistics,recover,matches
from imprint import context,twins
from freshink_scores import classify

STORIES=(*IDEAS,*EXTRA)
EXAMS=(*TYPES,*TASKS,*STORIES)


def recount(sub,task,codec,port):
    if task not in EXTRA:
        return prior(sub,task,codec,port)
    folder=report.DATA/sub
    doc=report.read(sub/(task+".json"))
    assert doc["config"]==digest(folder/"settings.json") and doc["mode"]==task
    raw=(folder/(task+".private")).read_bytes()
    assert sha256(raw).hexdigest()==doc["sha256"]
    answers=json.loads(raw)
    assert len(answers)==(120 if task in TASKS else 12)
    for sample in answers:
        assert set(sample)==({"draft",*REPLIES} if task in EXTRA else {"reply"})
        for key,r in sample.items():
            cap=LIMIT if key=="draft" else CAP
            ids=r["ids"]
            assert len(ids)<=cap and all(8<=j<len(port.mask) and port.mask[j] for j in ids)
            assert r["reason"]==("limit" if len(ids)==cap else "end")
            assert 0<=r["blocked"]<=min(cap,len(ids)+1)
            assert r["text"]==codec.decode([j-8 for j in ids])
    rows=assess(task,answers)
    assert rows==doc["rows"]
    metrics=dict(mode=task,n=len(rows),seconds=doc["seconds"],receipt=doc["sha256"])
    for k in ("stopped_reply","pieces","blocked"):
        metrics[k]=sum(v[k] for v in rows)
    if task not in EXTRA:
        metrics["passed"]=sum(v["passed"] for v in rows)
    else:
        for k in ("nwords","reached","early","late","job","use","ok","needed","switch",
                  "all_answers","through",*("get_"+k for k in REPLIES)):
            metrics[k]=sum(v[k] for v in rows)
        for j,(x,case,r) in enumerate(zip(answers,extra(),rows,strict=True)):
            text=x["draft"]["text"]
            r.update(pair=j//2,side=j%2,**context(text,case),**twins(text,answers[j^1]["draft"]["text"]))
    return rows,metrics


def receipt(seed,tables):
    from orchard_train import sources
    here=Path("v2orcharddata"+str(seed))
    data=report.read(here/"settings.json")
    assert data["reserve"]==mark() and data["test"]==lock() and data["seed"]==seed
    base=report.read(Path("v2spindledata"+str(seed))/"settings.json")
    assert base["sha256"]==data["previous"] and base["parts"][3]["sha256"]==data["displaced"]
    assert all(r==q for j,(r,q) in enumerate(zip(base["parts"],data["parts"],strict=True)) if j!=3)
    assert digest(report.DATA/here/"rival.u16")==data["rival"]
    assert digest(report.DATA/here/"stream.u16")==data["sha256"]
    assert data["row"]==3 and data["lines"][3]=="orchard"
    row=data["parts"][3]
    tables["course"].append(dict(seed=seed,row=3,course=data["sha256"],old=data["previous"],
         removed=data["displaced"],input=row["sha256"],extra=data["reserve"],targets=data["rival"],
         lesson_seed=data["orchard_seed"],questions=row["questions"],held=data["excluded_fresh"],
         **data["corpus"],**row["counts"],**data["added"]))
    for family in ("briefbase","equalres","balladlarge"):
        p=Path("v2orchardcontrol"+str(seed))/(family+".json")
        if not (report.DATA/p).exists():
            continue
        doc=report.read(p)
        assert doc["code"]==sources() and doc["script"]==digest(Path(__file__).with_name("orchard_fixture.py"))
        for r in doc["rows"]:
            assert r["lessons"]==data["sha256"] and r["exact"] and not r["training_updates"]
            assert r["before_clip"]>0 and r["rivals"]>0 and r["seed"]==seed and r["family"]==family
            tables["fixture"].append(dict(**r,receipt=digest(report.DATA/p),script=doc["script"]))


def verified(seed,panels,tables):
    found={}
    for course in SOURCES:
        src=Path("v2orchardmatch"+str(seed))/(course+".json")
        if not (report.DATA/src).is_file():
            continue
        doc=report.read(src)
        cfg=doc["plan"]
        expected={"_".join((v,a,k)):panels[v,a,k]["receipt"] for v in ALL for a in ARMS for k in STORIES}
        assert cfg["receipts"]==expected and cfg["seed"]==seed
        assert cfg["test"]==lock() and cfg["reserve"]==mark() and cfg["views"]==list(ALL)
        assert cfg["code"]==code()
        assert cfg["source"]==report.read(Path("v2"+course+"data"+str(seed))/"settings.json")["sha256"]
        assert set(doc["rows"])=={p+"_"+str(j) for p in expected for j in range(12)}
        found[course]=doc["rows"]
        tables["scans"].append(dict(seed=seed,course=course,turns=doc["turns"],words=doc["total"],
                  seconds=doc["seconds"],source=cfg["source"],receipt=digest(report.DATA/src),**code()))
    return found


def examine(r,seq,key,course):
    n=r["nwords"]
    # SPINDLE's scorer keys the just-trained row as spindle. Relabel after the check.
    both=statistics(n,{"spindle":seq[course][key],"refrain":seq["refrain"][key]})
    z=classify(dict(r,mode=r["mode"].removeprefix("x")),both)
    z={k.replace("spindle_","immediate_"):v for k,v in z.items()}
    all_sources=[recover(seq[u][key],n) for u in SOURCES]
    all_hits=matches(list(map(max,*all_sources)))
    other=matches(all_sources[0 if course=="spindle" else 2])
    return dict(index=r["index"],nwords=n,through=r["through"],**z,third8=other["match8"],
                third_longest=other["longest"],all8=all_hits["match8"],all_longest=all_hits["longest"])


def completed(panel,rows,seq,prefix,course):
    hits=[examine(r,seq,prefix+str(r["index"]),course) for r in rows]
    panel["empty"]=sum(r["nwords"]==0 for r in rows)
    panel["at1200"]=sum(r["nwords"]>=1200 for r in rows)
    panel["end1200"]=sum(r["nwords"]>=1200 and r["stopped_reply"] for r in rows)
    for flag in ("screen","strict"):
        panel[flag]=sum(r[flag] for r in hits)
        panel[flag+"_pairs"]=paired(hits,flag)
    for tag,k in (("union","union8"),("immediate","immediate_match8"),("all","all8")):
        panel[tag+"8"]=sum(r[k] for r in hits)
        panel[tag+"_pct"]=100*panel[tag+"8"]/panel["nwords"] if panel["nwords"] else ""
    return hits


def comparison(seed,arm,view,after,reference,old):
    claim=verdict(arm[4:]+str(seed),arm[:4],after,reference,old)
    c,b=after["long"],reference["long"]
    x=after["xlong"]
    change=c["strict"]-b["strict"]
    reused=b["immediate_pct"]-c["immediate_pct"] if c["nwords"] and b["nwords"] else ""
    novel=x["strict"]>=9 and x["strict_pairs"]>=4 and after["xshort"]["through"]>=9
    central=claim["numeric_only"] and c["strict"]>=9 and c["strict_pairs"]>=4
    return dict(arm=arm,view=view,**claim,through=c["through"],strict=c["strict"],
               strict_pairs=c["strict_pairs"],strict_delta=change,
               strict_gain_kept=change>=2 and old["retained"],
               earlier_visits=b["screen"],earlier_strict=b["strict"],on_new=x["strict"],
               before_new=reference["xlong"]["strict"],new_short=after["xshort"]["through"],
               at1200=c["at1200"],end1200=c["end1200"],length_delta=c["at1200"]-b["at1200"],
               item=c["get_item"],item_delta=c["get_item"]-b["get_item"],new_item=x["get_item"],
               removed_pct=reused,overlap_gain=reused!="" and reused>=30,
               required=central,transfer=novel,both=central and novel)


def narrow(a,b):
    assert a["view"]=="rival" and b["view"]=="plain" and a["seed"]==b["seed"] and a["arm"]==b["arm"]
    gain=a["strict"]-b["strict"]
    return dict(arm=a["arm"],seed=a["seed"],rival=a["strict"],plain=b["strict"],
                benefit=gain>=2 and a["retained"],delta=gain,fresh=a["on_new"]-b["on_new"],
                item=a["item"]-b["item"],fresh_item=a["new_item"]-b["new_item"],
                required=a["both"] and gain>=2 and a["strict_gain_kept"])


def emit():
    if not any(report.DATA.glob("v2orcharddata*/settings.json")):
        return
    from tokenizers import Tokenizer
    vocab=report.DATA/"v2books/edition1/alphabet.json"
    codec=Tokenizer.from_file(str(vocab))
    port=SheetAlphabet(vocab)
    tables=defaultdict(list)
    for seed in (1,2,3):
        if not (report.DATA/("v2orcharddata"+str(seed))/"settings.json").is_file():
            continue
        receipt(seed,tables)
        panels={}
        drafts={}
        prior={}
        for view in ("original",*VIEWS):
            for arm in ARMS:
                tag=arm[4:]+str(seed)
                suffix=arm+str(seed)
                source=Path(("v2spindleafter" if view=="original" else "v2orchard"+view)+suffix)
                if view!="original":
                    fit=training(arm,seed,view,tables)
                    if fit is None:
                        continue
                if not (report.DATA/source/"settings.json").exists():
                    continue
                cfg=report.read(source/"settings.json")
                meta=dict(view=view,arm=arm,seed=seed)
                if view!="original":
                    assert plan(arm,seed,view,cfg["origin"])==cfg
                    assert cfg["origin"]["sha256"]==fit["final"] and cfg["origin"]["fit"]==fit["settings"]
                    assert cfg["origin"]["origin"]==fit["origin"]
                    assert cfg["origin"]["alphabet"]==digest(vocab)
                    pre=report.read(Path("v2spindleafter"+suffix)/"settings.json")
                    for k in ("model","version","seed","choices","raw","temp","limit","cap","salt"):
                        assert cfg[k]==pre[k]
                    tables["settings"].append(dict(**meta,raw=cfg["raw"],weights=fit["final"],
                              test=lock(),proof=digest(report.DATA/source/"settings.json"),**cfg["program"]))
                    if (report.DATA/source/"earlier.json").is_file():
                        hist=older(source,tag,arm[:4],fit["final"],codec)
                        prior[view,arm]=hist
                        tables["previous"].append(dict(**meta,**hist))
                main=source
                additional=Path("v2orchard"+view+suffix)
                if view=="original" and (report.DATA/additional/"settings.json").is_file():
                    extra_cfg=report.read(additional/"settings.json")
                    assert plan(arm,seed,view,cfg["origin"])==extra_cfg
                    tables["settings"].append(dict(**meta,raw=cfg["raw"],weights=cfg["origin"]["sha256"],
                              test=lock(),proof=digest(report.DATA/additional/"settings.json"),**extra_cfg["program"]))
                for task in EXAMS:
                    source=additional if task in EXTRA else main
                    if not (report.DATA/source/(task+".json")).exists():
                        continue
                    rows,metrics=recount(source,task,codec,port)
                    panels[view,arm,task]=metrics
                    if task in STORIES:
                        drafts[view,arm,task]=rows
                        for flag in ("needed","ok","through"):
                            metrics[flag+"_pairs"]=paired(rows,flag)
                        tables["drafts_"+str(seed)].extend(dict(**meta,**r) for r in rows)
                    else:
                        tables["panels"].append(dict(**meta,**metrics))
                        if view!="original":
                            tables["detail_"+view+str(seed)].extend(dict(**meta,**r) for r in rows)
        matches=verified(seed,panels,tables)
        for (v,a,k),rows in drafts.items():
            observation=panels[v,a,k]
            meta=dict(view=v,arm=a,seed=seed)
            seq=matches
            if len(seq)==len(SOURCES):
                prefix=v+"_"+a+"_"+k+"_"
                hits=completed(observation,rows,seq,prefix,"spindle" if v=="original" else "orchard")
                tables["reuse_"+str(seed)].extend(dict(**meta,mode=k,**x) for x in hits)
                tables["stories"].append(dict(**meta,**observation))
            else:
                tables["pending"].append(dict(**meta,**observation))
        for a in ARMS:
            done={}
            for v in VIEWS:
                if (v,a) not in prior:
                    continue
                if not all((t,a,k) in panels for t in (v,"original") for k in EXAMS):
                    continue
                x,y=({k:panels[t,a,k] for k in EXAMS} for t in (v,"original"))
                if any("screen" not in group[k] for group in (x,y) for k in STORIES):
                    continue
                done[v]=comparison(seed,a,v,x,y,prior[v,a])
                tables["decisions"].append(done[v])
            if len(done)==2:
                tables["contrasts"].append(narrow(done["rival"],done["plain"]))
    print("ORCHARD",len(tables["fits"]),"fit stages",len(tables["decisions"]),"decisions")
    for key,data in tables.items():
        if data:
            report.output("orchard_"+key+".csv",data)


if __name__=="__main__":
    emit()
