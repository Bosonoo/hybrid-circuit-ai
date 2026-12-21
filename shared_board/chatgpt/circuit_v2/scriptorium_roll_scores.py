"""SCRIPTORIUM. Regenerate the story evidence and counterfactuals without publishing prose."""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import scriptorium_run as run
from scriptorium_run import (PANEL,ENGINES,PARENTS,CONDITIONS,COURSES,scope,phases,panel,lock,
                            N,LIMIT,verify,proof,digest,signature,named,cases,carry,read)
from scriptorium_engine import SAMPLE
from scriptorium_hold_scores import H,take,Tokenizer
from midstream_cases import clean,exact


def settings(a,i,k,engine,p,codec,t):
    cfg=take(p/"settings.json")
    legacy=k=="prior"
    z=run.old.original.fitted(H,a,i,"independent") if legacy else run.old.fitted(H,a,i,k)
    entry=take(z/"approved.json")
    src=take(z/"settings.json")
    ref=dict(checkpoint=entry["checkpoint"],sha256=entry["flat"],
        count=src["inherited" if legacy else "total"],alphabet=src["alphabet"])
    expected=run.method(a,i,k,ref,engine)
    # The study records the exact library version used to draw each answer.
    expected["software"]=cfg["software"]
    parity=cfg["parity"]
    assert cfg==dict(**expected,parity=parity)
    assert parity["exact"]==N*SAMPLE and parity["active"]>0
    assert cfg["hold"]==lock() and cfg["alphabet"]==digest(H/"v2books/edition1/alphabet.json")
    flat={s:v for s,v in cfg.items() if s not in ("parity","code","parts","cuts")}
    t["settings"].append(dict(**flat,head=cfg["cuts"][0],follow=cfg["cuts"][1],
          evidence=digest(p/"settings.json"),parts=signature(cfg["parts"]),**parity,
          **{"code_"+s:v for s,v in cfg["code"].items()}))


def attempts(tag,p,t):
    for f in sorted(p.glob("*/begin.json")):
        s=f.parent
        b=take(f)
        mode=b["phase"]
        k=tag["course"]
        e=tag["engine"]
        assert s.name==mode+str(b["attempt"]) and b["entry"]==digest(Path(run.__file__))
        assert b["parts"]==list(phases(k,mode))
        assert (b["arm"],b["seed"],b["course"],b["engine"])==(tag["actor"],tag["seed"],k,e)
        label=dict(**tag,phase=mode,attempt=b["attempt"],begin=digest(f))
        t["started"].append(label)
        if (s/"stopped.json").exists():
            t["stops"].append(dict(**label,**take(s/"stopped.json")))
            continue
        if not (s/"finished.json").exists():
            continue
        d=take(s/"finished.json")
        assert d["begin"]==label["begin"] and d["setup"]==digest(p/"settings.json")
        assert d["files"]=={n:digest(p/(n+".json")) for n in b["parts"]}
        assert d["samples"]==("cpu" if e=="cpu" else digest(s/"samples.jsonl"))
        monitor=[] if e=="cpu" else take(s/"samples.jsonl",True)
        t["done"].append(dict(**label,seconds=d["seconds"],ticks=d["ticks"],samples=d["samples"],
               hottest=max((r["celsius"] for r in monitor),default=0),count=len(monitor),
               remaining=min((r["disk"] for r in monitor),default=0),proof=digest(s/"finished.json")))


def checks(doc,codec,case):
    assert len(doc)==2
    for records in doc:
        assert len(records)==N
        for rec in records:
            assert set(rec)=={"story",*run.questions(case),*(["opening"] if carry(case) else [])}
            for name,text in rec.items():
                n={"opening":64,"story":LIMIT}.get(name,12)
                ids=text["ids"]
                assert len(ids)<=n and all(8<=j<4096 for j in ids)
                assert text["text"]==codec.decode([j-8 for j in ids])
                assert text["reason"]==("limit" if len(ids)==n else "end")
                assert 0<=text["blocked"]<=min(n,len(ids)+1)


def branch(tag,part,raw,changed,base,now,t):
    tasks=cases("return")
    pairs=[]
    for ix,(x,y) in enumerate(zip(base,now,strict=True)):
        j,d=ix%N,ix//N
        assert x["j"]==y["j"]==j and x["draw"]==y["draw"]==d
        r=raw[d][j]
        v=changed[d][j]
        a=named("return",tasks[j],r)
        b=named("return",tasks[j],raw[1-d][j])
        ok=int(bool(a and b and a.casefold()!=b.casefold()))
        assert x["different"]==y["different"]==ok and r["opening"]==v["opening"]
        before=clean(r["story"]["text"])
        after=clean(v["story"]["text"])
        item=dict(j=j,draw=d,eligible=ok,changed=int(r["story"]!=v["story"]),
            donor_before=ok*exact(r["name"],b),donor_after=ok*exact(v["name"],b),
            in_tail_before=ok*int(b.casefold() in before[900:]),
            in_tail_after=ok*int(b.casefold() in after[900:]))
        for s in ("name","first100","late","late_item","object","role","complete"):
            item["gain_"+s]=int(y[s]>x[s])
            item["loss_"+s]=int(y[s]<x[s])
        pairs.append(item)
        t["pairs"].append(dict(**tag,part=part,**item))
    t["swap"].append(dict(**tag,part=part,n=len(pairs),
        **{s:sum(u[s] for u in pairs) for s in pairs[0] if s not in ("j","draw")}))


def evidence():
    t=defaultdict(list)
    codec=Tokenizer.from_file(str(H/"v2books/edition1/alphabet.json"))
    for i in (1,2,3):
        for a in PARENTS:
            for engine in ENGINES:
                history={}
                for k in CONDITIONS:
                    p=run.folder(H,a,i,k,engine)
                    if not p.is_dir():
                        continue
                    tag=dict(actor=a,seed=i,course=k,engine=engine)
                    attempts(tag,p,t)
                    if not (p/"settings.json").exists():
                        continue
                    settings(a,i,k,engine,p,codec,t)
                    restarted=(p/"restart.json").is_file()
                    if restarted:
                        assert take(p/"restart.json")==proof(p,k,take)
                    book={}
                    for part in scope(k):
                        if not (p/(part+".json")).is_file():
                            continue
                        docs,items,r=verify(p,part,take)
                        checks(docs,codec,panel(part))
                        label=dict(**tag,part=part)
                        t["stories"].extend(dict(**label,**item) for item in items)
                        t["panels"].append(dict(**label,**r["score"],seconds=r["seconds"],calls=r["calls"],
                              words_hash=r["proof"],items=r["items"],evidence=digest(p/(part+".json")),
                              restarted=int(restarted),restart=digest(p/"restart.json") if restarted else "pending"))
                        for x in r["replay"]:
                            t["states"].append(dict(**label,draw=x["draw"],episode=x["steps"],
                                before=x["prefix"],entry=x["first"],snapshot=x["snapshot"],last=x["state"],**x["witness"]))
                        if part not in PANEL:
                            branch(tag,part,book["return"][0],docs,book["return"][1],items,t)
                        book[part]=docs,items,r
                    if restarted:
                        assert len(book)==len(scope(k))
                        history[k]=book
                if all(k in history for k in CONDITIONS):
                    for part in PANEL:
                        scores={k:v[part][2]["score"] for k,v in history.items()}
                        strong=scores["early"]["late"]
                        delta=strong-scores["open"]["late"]
                        t["timing"].append(dict(actor=a,seed=i,engine=engine,part=part,
                              entry=scores["prior"]["late"],early=strong,open=scores["open"]["late"],
                              gain=delta,late_gate=int(strong>=12 and delta>=4),
                              ready=scores["early"]["gate"],complete=scores["early"]["strict"]))
    return t


def emit():
    t=evidence()
    for name,batch in t.items():
        for j in range(0,len(batch),650):
            report.output("scriptorium_roll_"+name+"_%02d.csv"%(1+j//650),batch[j:j+650])
    print("SCRIPTORIUM stories",len(t["settings"]),len(t["done"]),len(t["panels"]),
         len(t["stories"]),len(t["timing"]))


if __name__=="__main__":
    emit()
