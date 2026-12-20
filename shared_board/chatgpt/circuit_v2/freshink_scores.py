"""Recount ordinary replies, retention, draft reuse and paired course contrasts."""
from collections import defaultdict
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from ribbon_port import SheetAlphabet
from freshink_fits import training,older
from freshink_run import VIEWS,ARMS,plan,digest,lock,TASKS,TYPES,IDEAS
from freshink_match import SOURCES,code
from spindle_scores import verify_match,recount,statistics,paired,verdict

EXAMS=(*TYPES,*TASKS,*IDEAS)


def verified(seed,panels,tables):
    orig={}
    if all(("original",a,k) in panels for a in ARMS for k in IDEAS):
        orig,_=verify_match("after",seed,{(a,k):panels["original",a,k] for a in ARMS for k in IDEAS})
    matches={}
    for course in SOURCES:
        src=Path("v2freshinkmatch"+str(seed))/(course+".json")
        if not (report.DATA/src).is_file():
            continue
        doc=report.read(src)
        cfg=doc["plan"]
        expected={"_".join((v,a,k)):panels[v,a,k]["receipt"]
                  for v in VIEWS for a in ARMS for k in IDEAS}
        assert cfg["receipts"]==expected and cfg["seed"]==seed
        assert cfg["test"]==lock() and cfg["views"]==list(VIEWS) and cfg["code"]==code()
        assert cfg["source"]==report.read(Path("v2"+course+"data"+str(seed))/"settings.json")["sha256"]
        assert set(doc["rows"])=={p+"_"+str(j) for p in expected for j in range(12)}
        matches[course]=doc["rows"]
        tables["scans"].append(dict(seed=seed,course=course,turns=doc["turns"],words=doc["total"],
                  seconds=doc["seconds"],source=cfg["source"],receipt=digest(report.DATA/src),**code()))
    return orig,matches


def classify(row,hits):
    n=row["nwords"]
    strict=int(n>0 and hits["longest"]<32 and hits["union8"]*100<=n*15)
    passed=row["through"]
    return dict(**hits,dual_limit=strict,
                screen=passed*int(row["mode"]=="short" or hits["within"]),
                strict=passed*strict)


def completed(panel,rows,seq,prefix):
    hits=[]
    for r in rows:
        key=prefix+str(r["index"])
        found=statistics(r["nwords"],{s:seq[s][key] for s in SOURCES})
        hits.append(dict(index=r["index"],nwords=r["nwords"],through=r["through"],**classify(r,found)))
    panel["empty"]=sum(r["nwords"]==0 for r in rows)
    panel["at1200"]=sum(r["nwords"]>=1200 for r in rows)
    panel["end1200"]=sum(r["nwords"]>=1200 and r["stopped_reply"] for r in rows)
    for flag in ("screen","strict"):
        panel[flag]=sum(r[flag] for r in hits)
        panel[flag+"_pairs"]=paired(hits,flag)
    panel["union8"]=sum(r["union8"] for r in hits)
    panel["spindle8"]=sum(r["spindle_match8"] for r in hits)
    for tag in ("union","spindle"):
        panel[tag+"_pct"]=100*panel[tag+"8"]/panel["nwords"] if panel["nwords"] else ""
    return hits


def comparison(seed,arm,view,after,reference,old):
    claim=verdict(arm[4:]+str(seed),arm[:4],after,reference,old)
    c,b=after["long"],reference["long"]
    change=c["strict"]-b["strict"]
    reused=(b["spindle_pct"]-c["spindle_pct"] if c["nwords"] and b["nwords"] else "")
    return dict(arm=arm,view=view,**claim,through=c["through"],strict=c["strict"],
                strict_pairs=c["strict_pairs"],strict_delta=change,
                strict_gain_kept=change>=2 and old["retained"],
                earlier_visits=b["screen"],earlier_strict=b["strict"],
                at1200=c["at1200"],end1200=c["end1200"],length_delta=c["at1200"]-b["at1200"],
                job=c["get_job"],job_delta=c["get_job"]-b["get_job"],
                removed_pct=reused,overlap_gain=reused!="" and reused>=30 and c["at1200"]>=b["at1200"])


def selective(a,b):
    assert a["view"]=="select" and b["view"]=="even" and a["arm"]==b["arm"] and a["seed"]==b["seed"]
    gain=a["long_visits"]-b["long_visits"]
    return dict(arm=a["arm"],seed=a["seed"],select=a["long_visits"],even=b["long_visits"],
                benefit=gain>=2,benefit_kept=gain>=2 and a["retained"],delta=gain,
                strict_delta=a["strict"]-b["strict"],length_delta=a["at1200"]-b["at1200"],
                job_delta=a["job"]-b["job"],both=a["gain_long_kept"] and gain>=2)


def emit():
    if not any(report.DATA.glob("v2freshinkpre*/settings.json")):
        return
    from tokenizers import Tokenizer
    vocab=report.DATA/"v2books/edition1/alphabet.json"
    codec=Tokenizer.from_file(str(vocab))
    port=SheetAlphabet(vocab)
    tables=defaultdict(list)
    for seed in (1,2,3):
        panels={}
        drafts={}
        prior={}
        for view in ("original",*VIEWS):
            for arm in ARMS:
                tag=arm[4:]+str(seed)
                suffix=arm+str(seed)
                source=Path(("v2spindleafter" if view=="original" else "v2freshink"+view)+suffix)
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
                for task in EXAMS:
                    if not (report.DATA/source/(task+".json")).exists():
                        continue
                    rows,metrics=recount(source,task,codec,port)
                    panels[view,arm,task]=metrics
                    if task in IDEAS:
                        drafts[view,arm,task]=rows
                        for flag in ("needed","ok","through"):
                            metrics[flag+"_pairs"]=paired(rows,flag)
                        tables["drafts"].extend(dict(**meta,**r) for r in rows)
                    else:
                        tables["panels"].append(dict(**meta,**metrics))
                        if view!="original":
                            tables["detail_"+view+str(seed)].extend(dict(**meta,**r) for r in rows)
        original,matches=verified(seed,panels,tables)
        for (v,a,k),rows in drafts.items():
            observation=panels[v,a,k]
            meta=dict(view=v,arm=a,seed=seed)
            seq=original if v=="original" else matches
            if len(seq)==len(SOURCES):
                prefix=("" if v=="original" else v+"_")+a+"_"+k+"_"
                hits=completed(observation,rows,seq,prefix)
                tables["reuse"].extend(dict(**meta,mode=k,**x) for x in hits)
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
                if any("screen" not in group[k] for group in (x,y) for k in IDEAS):
                    continue
                done[v]=comparison(seed,a,v,x,y,prior[v,a])
                tables["decisions"].append(done[v])
            if len(done)==2:
                tables["contrasts"].append(selective(done["select"],done["even"]))
    print("FRESHINK",len(tables["fits"]),"fit stages",len(tables["decisions"]),"decisions")
    for key,data in tables.items():
        if data:
            report.output("freshink_"+key+".csv",data)


if __name__=="__main__":
    emit()
