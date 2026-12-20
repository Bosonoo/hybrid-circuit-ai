"""Recompute the private SPINDLE exam and export only numeric evidence and hashes."""
from hashlib import sha256
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from ribbon_port import SheetAlphabet
from spindle_run import (IDEAS,TYPES,TASKS,REPLIES,assess,code,noises,filekey,digest,
                         lock,TEMP,LIMIT,CAP,SALT)
from spindle_match import SOURCES,ARMS,code as sequence_code,statistics
from imprint import context,twins
from spindle_cases import works


def recount(sub,task,codec,port):
    folder=report.DATA/sub
    doc=report.read(sub/(task+".json"))
    assert doc["config"]==digest(folder/"settings.json") and doc["mode"]==task
    raw=(folder/(task+".private")).read_bytes()
    assert sha256(raw).hexdigest()==doc["sha256"]
    answers=json.loads(raw)
    assert len(answers)==(120 if task in TASKS else 12)
    for sample in answers:
        assert set(sample)==({"draft",*REPLIES} if task in IDEAS else {"reply"})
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
    if task not in IDEAS:
        metrics["passed"]=sum(v["passed"] for v in rows)
    else:
        for k in ("nwords","reached","early","late","job","use","ok","needed","switch",
                  "all_answers","through",*("get_"+k for k in REPLIES)):
            metrics[k]=sum(v[k] for v in rows)
        for j,(x,case,r) in enumerate(zip(answers,works(),rows,strict=True)):
            text=x["draft"]["text"]
            r.update(pair=j//2,side=j%2,**context(text,case),**twins(text,answers[j^1]["draft"]["text"]))
    return rows,metrics


def verify_match(when,seed,arms):
    result={}
    metadata=[]
    folder=Path("v2spindlematch"+when+str(seed))
    for name in SOURCES:
        fn=folder/(name+".json")
        if not (report.DATA/fn).exists():
            continue
        v=report.read(fn)
        plan=v["plan"]
        assert plan["test"]==lock() and plan["code"]==sequence_code()
        assert plan["seed"]==seed and plan["phase"]==when
        data=report.read(Path("v2"+name+"data"+str(seed))/"settings.json")
        assert plan["source"]==data["sha256"]
        expected={t+"_"+k:arms[t,k]["receipt"] for t in ARMS for k in IDEAS}
        assert plan["receipts"]==expected
        assert set(v["rows"])=={t+"_"+str(i) for t in expected for i in range(12)}
        result[name]=v["rows"]
        metadata.append(dict(course=name,phase=when,seed=seed,turns=v["turns"],tokens=v["total"],
                             seconds=v["seconds"],data=plan["source"],proof=digest(report.DATA/fn)))
    return result,metadata


def paired(rows,k):
    return sum(x[k]*y[k] for x,y in zip(rows[::2],rows[1::2],strict=True))


def verdict(tag,mode,now,before,old):
    b,a=before,now
    short=a["short"]["through"]
    long=a["long"]["screen"]
    pairs=a["long"]["screen_pairs"]
    sh_gain=short-b["short"]["through"]
    long_gain=long-b["long"]["screen"]
    controls=all(a[k]["passed"]>=10 for k in TYPES)
    additional=all(a[k]["passed"]>=108 for k in TASKS)
    kept=old["retained"]
    return dict(model=tag,trial=mode,seed=int(tag[-1]),short=short,long_visits=long,long_pairs=pairs,
                gain_short=sh_gain,gain_long=long_gain,every_control=controls,every_task=additional,
                retained=kept,gain_short_kept=sh_gain>=3 and kept,gain_long_kept=long_gain>=2 and kept,
                numeric_only=kept and short>=9 and pairs>=4 and controls and additional)


def emit():
    from tokenizers import Tokenizer
    from spindle_fits import emit as fits
    vocab=report.DATA/"v2books/edition1/alphabet.json"
    if not vocab.exists():
        return
    codec=Tokenizer.from_file(str(vocab))
    port=SheetAlphabet(vocab)
    history=fits(codec)
    tables={k:[] for k in ("settings","drafts","stories","panels","matches","overlap","decisions")}
    for seed in (1,2,3):
        raw=sha256(noises(seed).numpy().tobytes()).hexdigest()
        compared={}
        for when in ("prior","after"):
            arms={}
            details={}
            for arm in ARMS:
                f,mode=arm[4:],arm[:4]
                tag=f+str(seed)
                sub=Path(filekey(f,seed,mode,when))
                folder=report.DATA/sub
                if not (folder/"settings.json").exists():
                    continue
                cfg=report.read(sub/"settings.json")
                assert cfg["model"]==tag and cfg["version"]==mode and cfg["seed"]==seed and cfg["phase"]==when
                assert cfg["choices"]==lock() and cfg["program"]==code() and cfg["raw"]==raw
                assert (cfg["temp"],cfg["limit"],cfg["cap"],cfg["salt"])==(TEMP,LIMIT,CAP,SALT)
                src=Path(("v2refrainfit" if when=="prior" else "v2spindlefit")+mode+tag)
                end=report.read(src/"progress.jsonl",True)[-1]
                assert end["kind"]=="finished" and end["sha256"]==cfg["origin"]["sha256"]
                assert cfg["origin"]["alphabet"]==digest(vocab)
                meta=dict(model=tag,trial=mode,phase=when,seed=seed)
                tables["settings"].append(dict(**meta,raw=raw,weights=end["sha256"],conditions=lock(),
                                                limit=LIMIT,temp=TEMP,cap=CAP,salt=SALT,
                                                proof=digest(folder/"settings.json"),**cfg["program"]))
                for task in (*TYPES,*TASKS,*IDEAS):
                    if not (folder/(task+".json")).is_file():
                        continue
                    rows,metrics=recount(sub,task,codec,port)
                    arms[arm,task]=dict(**meta,**metrics)
                    if task in IDEAS:
                        details[arm,task]=[dict(**meta,**r) for r in rows]
                    else:
                        tables.setdefault("details_"+when+str(seed),[]).extend(dict(**meta,**r) for r in rows)
            seq,stats=verify_match(when,seed,arms)
            tables["matches"].extend(stats)
            for (arm,k),panel in arms.items():
                compared[when,arm,k]=panel
                if k not in IDEAS:
                    tables["panels"].append(panel)
                    continue
                rows=details[arm,k]
                tables["drafts"].extend(rows)
                for key in ("ok","needed","through"):
                    panel[key+"_pairs"]=paired(rows,key)
                panel.update(screen="",screen_pairs="")
                if len(seq)==len(SOURCES):
                    marked=[]
                    for d in rows:
                        key=arm+"_"+k+"_"+str(d["index"])
                        hits=statistics(d["nwords"],{s:seq[s][key] for s in SOURCES})
                        val=d["through"]*int(k=="short" or hits["within"])
                        marked.append(dict(**{t:d[t] for t in ("model","trial","phase","seed","mode","index","nwords")},
                                           **hits,screen=val))
                    tables["overlap"].extend(marked)
                    panel.update(screen=sum(v["screen"] for v in marked),screen_pairs=paired(marked,"screen"))
                tables["stories"].append(panel)
        for arm in ARMS:
            tag=arm[4:]+str(seed)
            mode=arm[:4]
            if (tag,mode) not in history:
                continue
            tests=(*IDEAS,*TYPES,*TASKS)
            if not all((phase,arm,t) in compared and compared[phase,arm,t].get("screen",0)!=""
                       for phase in ("prior","after") for t in tests):
                continue
            a,b=({t:compared[phase,arm,t] for t in tests} for phase in ("after","prior"))
            tables["decisions"].append(verdict(tag,mode,a,b,history[tag,mode]))
    for k,rows in tables.items():
        if rows:
            report.output("spindle_"+k+".csv",rows)


if __name__=="__main__":
    emit()
