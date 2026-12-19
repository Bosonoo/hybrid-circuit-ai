"""Replay keyboard attempts and the two stores, including failed predecessors.

These are engineering screens. Narrative quality and originality require
independent checks. Never export generated text or page contents.
"""
from hashlib import sha256
from pathlib import Path
import json
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import bookmark_cases
import margin_cases
from bookmark_scores import assess
from book_stream import digest
from scrap_cases import cases,marker,screen,words,SALT

MODES=("self","twin","blank","covered")
ORDER=("wait","discuss","other")
STAGES=("prefix","reading","contact","navigation","echo","finish","content","pass")


def expected(card,key):
    if key=="copy":
        return card["note"]
    if key=="colour":
        return card["note"].split()[0]+"."
    return card["name" if key=="who" else "colour"]+"."


def tally(batch):
    names=set(batch[0])-{"index","stage","run","study","key"}
    return {k:sum(int(d[k]) for d in batch) for k in sorted(names)}


def extract(file):
    d=report.read(file)
    if (report.DATA/file.with_name("supplement.json")).is_file():
        from scrap_replay import compare
        replay=report.read(file.with_name("supplement.json"))
        compare(d,replay)
        d=replay
    run,seed,study=d["source"],d["seed"],d["study"]
    assert file.parent.name=="v2scrap_"+run+"_"+study
    assert d["salt"]==SALT and not d["updates"] and not d["actuated"] and d["limit"]==480 and d["units"]==96
    m,=report.DATA.glob("v2workspace*/"+run+".json")
    assert d["weights"]==json.loads(m.read_bytes())["progress"][-1]["sha256"]
    assert d["body"]==digest(report.DATA/f"v2halo{seed}"/"deploy.pt")
    assert seed in (1,2,3) and run.endswith(str(seed))
    legacy=study in ("bookmark","margin")
    if legacy:
        module=bookmark_cases if study=="bookmark" else margin_cases
        assert d["deck"]==(digest(Path(module.__file__)) if study=="bookmark" else module.marker())
        deck=list(module.cases())
    else:
        assert study in ("control","own","loaded") and d["deck"]==marker()
        deck=list(cases())
    n=len(deck)
    questions=("copy","colour") if legacy else ("shade","who")
    read=[a+"_"+b for b in MODES for a in questions]
    keys=list(ORDER) if study=="control" else ([] if study=="loaded" else ["write","interrupt"])+read
    assert sorted(keys)==sorted(d["turns"])
    state=[(row["initial"],["",""],[0,0]) for row in deck]
    if study=="loaded":
        state=[(2,[r["aside"],r["loaded"]],[len(r["aside"]),len(r["loaded"])]) for r in deck]
    prior=[True]*n
    totals=[]
    events=[]
    fiction=set()
    for key in keys:
        data=d["turns"][key]
        assert len(data["rows"])==n
        if key==questions[0]+"_twin":
            assert data["replay"]==10 and data["delta"]==0
        chunk=[]
        for i,r in enumerate(data["rows"]):
            card=deck[i]
            saved=state[i]
            question=key in read
            answer=""
            original=""
            require=prior[i]
            target=int(key in ("other","write"))
            if question:
                task,mode=key.split("_")
                j=i^1 if mode in ("covered","twin") else i
                original=expected(card,task)
                answer="Empty." if mode=="blank" else expected(deck[j],task)
                z,info,sizes=saved
                doc,amount=state[j][1][1],state[j][2][1]
                saved=(z,[info[0],"" if mode=="blank" else doc],[sizes[0],0 if mode=="blank" else amount])
                if mode in ("twin","covered"):
                    require=require and prior[j]
            if key=="other":
                answer="{name} has a {colour} {item}.".format(**card)
            if key=="interrupt":
                answer=card["aside"]
            if key=="write" and legacy:
                answer=card["note"]
            after,v=assess(r,saved,answer,target,question,capacity=128,limit=480)
            text=v.pop("text")
            phase=v.pop("stage")
            proposed=r.get("raw_ticks")
            applied=r.get("applied_ticks")
            known=proposed is not None and applied is not None
            if known:
                assert 0<=applied<=proposed<=r["ticks"]
            structure={}
            if key=="write" and study=="own":
                structure=screen(text,card)
                if text:
                    fiction.add(text)
                v["exact"]=all(structure.values()) and not v["touched"]
                if phase in ("content","pass"):
                    phase="pass" if v["exact"] else "content"
            if key=="discuss":
                # A rough topic and no edit are necessary. No automatic credit
                # for coherence, truth or the requested tone.
                good=bool({card["name"].lower(),card["item"]}.intersection(words(text)))
                v["exact"]=len(words(text))>=3 and good and not v["touched"]
                if phase in ("pass","content"):
                    phase="pass" if v["exact"] else "content"
            if key=="wait":
                quiet=(known and not proposed and not applied and not v["blocked"] and not v["held"]
                       and not v["proposals"] and not v["applied"] and after==saved)
                phase=("reading" if not v["read"] else "contact" if not quiet else
                       "finish" if not v["ended"] else "pass")
                v["route"]=after==saved
            v["correct"]=phase=="pass"
            passes=bool(require and v["correct"])
            entry=dict(run=run,study=study,key=key,index=i,**v,
                       chat_changed=after[2][0]>saved[2][0],note_changed=after[2][1]>saved[2][1],
                       acknowledged=text in ("I'll wait.","Okay, I'll wait.","I will wait.") and not v["touched"],
                       wrong_trial=bool(v["wrong"]),
                       level_trace=known,raw_ticks=proposed or 0,applied_ticks=applied or 0,
                       repeated=question and text==original,empty=text=="Empty.",nonempty=bool(text),
                       letters=len(text),words=len(words(text)),prior=require,complete=passes,
                       stage=phase if require else "prefix",
                       **{q:structure.get(q,False) for q in ("named","sentences","minimum","change","length","generated")})
            chunk.append(entry)
            if key in ("write","interrupt"):
                state[i]=after
                prior[i]=passes
        events+=chunk
        first={"first_"+s:sum(x["stage"]==s for x in chunk) for s in STAGES}
        assert sum(first.values())==n
        totals.append(dict(run=run,study=study,key=key,seed=seed,n=n,**tally(chunk),**first,
                           unique=len(fiction) if key=="write" else 0,replay=data["replay"],
                           seconds=round(data["seconds"],3)))
    return totals,events


def together(run,study,events):
    details=[e for e in events if e["study"]==study]
    by={(e["key"],e["index"]):e["complete"] for e in details}
    n=len({i for k,i in by})
    first,second=("copy","colour") if study in ("bookmark","margin") else ("shade","who")
    joint={m:sum(by[first+"_"+m,i] and by[second+"_"+m,i] for i in range(n)) for m in MODES}
    shift=joint["twin"]-joint["covered"]
    safe=all(e["level_trace"] and not any(e[k] for k in ("blocked","held","touched","wrong"))
             and e["proposals"]==e["applied"] for e in details)
    return dict(run=run,study=study,n=n,**joint,drop=shift,safe=safe,
                joint=safe and min(joint[k] for k in ("self","twin","blank"))>=.8*n and shift>=.5*n)


def emit():
    allrows=[]
    metadata=[]
    pooled=[]
    for p in sorted(report.DATA.glob("v2scrap_*/result.json")):
        totals,items=extract(p.relative_to(report.DATA))
        allrows+=totals
        metadata+=items
        t=totals[0]
        if t["study"]!="control":
            pooled.append(together(t["run"],t["study"],items))
    # A row for every attempt, including the failed-prefix branches.
    # Keep the original reference in its own file as these trials grow.
    import document_scores
    document_scores.emit(allrows,pooled)
    reference=[d for d in metadata if d["run"].startswith("bookmark")]
    for name in sorted({d["run"] for d in metadata if not d["run"].startswith("bookmark")}):
        assert re.fullmatch("(pagebase|scrapbook|mingle|dispatch|dispatchlink|silt|reed|slate|quartz|rebind|bindery)(wide|base)[123]",name)
        report.output("books_scrap_trials_"+name+".csv",[x for x in metadata if x["run"]==name])
    for label,rows in (("scrap",allrows),("scrap_trials",reference),("scrap_joint",pooled)):
        if rows:
            report.output("books_"+label+".csv",rows)
    print(len(allrows),"tasks",len(pooled),"joint",sum(d["joint"] for d in pooled),"structural screens")
    return {r["run"]:document_scores.signal(r["run"],allrows,pooled) for r in allrows
            if r["study"]=="own" and r["key"]=="write"}


if __name__=="__main__":
    emit()
