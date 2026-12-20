"""Read frozen FEEDBACK evidence, regenerate conditions, audit answer scores."""
from pathlib import Path
from collections import defaultdict
import sys
import json
import math

sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from tokenizers import Tokenizer
from feedback_cases import (TRIALS,KEYS,BRIEF,LONG,ARMS,CORE,WIDTH,audit,inputs,
              messages,question,classify,accurate,facts)
from feedback_run import (LOCK,config,name,key,paths,signature,digest,SITES,scores,hearing)
from filament_scores import archive
from rollcall_cases import header

R=report.DATA
SOURCES={"short":"short",**{v:"neutral" for v in BRIEF},**{v:"same" for v in LONG}}


def summarize(rows):
    assert len(rows)==24
    m={"trials":len(rows),**{k:sum(x[k] for x in rows) for k in rows[0] if k!="class"}}
    assert m["first"]-m["spoiled"]+m["rescued"]==m["immediate"]
    assert m["complete"]<=m["durable"]<=min(m["immediate"],m["later"],m["different"])
    m["together"]=sum(x["first"]*x["complete"] for x in rows)
    m["delayed_recoveries"]=sum((1-x["first"])*x["later"] for x in rows)
    m["bad_both"]=sum((1-x["first"])*(1-x["immediate"]) for x in rows)
    return m


def compare(v,base):
    alive=sum(a["first"]*b["immediate"]*(1-a["immediate"]) for a,b in zip(v,base,strict=True))
    gained=sum(a["immediate"]*(1-b["immediate"]) for a,b in zip(v,base,strict=True))
    lost=sum(b["immediate"]*(1-a["immediate"]) for a,b in zip(v,base,strict=True))
    diff={q+"_delta":sum(a[q]-b[q] for a,b in zip(v,base,strict=True)) for q in
          ("immediate","later","different","neighbour","durable","complete","rescued","spoiled",
           "immediate_supplied","later_supplied","collateral")}
    assert gained-lost==diff["immediate_delta"]
    return dict(gained=gained,lost=lost,additional_spoiled=alive,**diff)


def check(t,cfg,model,p,batch,d,k,stage,form,ref,encode,decode,restart):
    slug=key(d,k,stage,form)
    part=p/(slug+".json")
    if not (R/part).is_file():
        return None
    doc=report.read(part)
    assert doc["settings"]==signature(cfg)
    raw=archive(part.with_suffix(".private"),doc["raw"])
    tag=d+"_"+k+str(form)+"_"+stage
    first=raw["first"]
    assert first==[x["greedy"] for x in ref[tag]]
    a=dict(**model,deck=d,field=k,when=stage,form=form)
    assert set(doc["details"])==set(ARMS)
    disk=stage=="user" and form==0
    verify=bool(restart and disk)
    t["logs"].append(dict(**a,first_state=doc["after"],seconds=doc["seconds"],
                    inputs=doc["raw"],receipt=digest(R/part),restarted=int(verify)))
    for v in ARMS:
        result=doc["details"][v]
        ids=messages(encode,batch,k,form,first,v)
        assert signature(ids)==raw[v]["ids"]==result["ids"]
        assert len(ids[0])==raw[v]["contacts"]==result["contacts"]
        assert result["start"]==doc["after"] and all(result[q]==raw[v][q] for q in raw[v] if q not in SITES)
        assert result["later_proof"]==signature(raw[v]["later"])
        answers=hearing(raw,v,first,raw["earlier"])
        for replies in answers.values():
            for g in replies:
                assert g["text"]==decode(g["ids"])
                assert g["reason"]==("limit" if len(g["ids"])==cfg["cap"] else "end")
                assert 0<=len(g["ids"])<=cfg["cap"] and 0<=g["blocked"]<=cfg["cap"]
        values=scores(batch,k,v,answers)
        assert values==result["scores"]
        if disk:
            assert digest(R/p/(slug+"_"+v+".npz"))==result["stored"]
            if verify:
                assert restart["rows"][slug][v]==[result["later_proof"],result["later_state"]]
        else:
            assert result["stored"]==""
        t["restores"].append(dict(**a,feedback=v,contacts=result["contacts"],
               feedback_receipt=result["ids"],after=result["after"],file=result["stored"],
               delayed=result["later_proof"],continued=result["later_state"],
               disk=int(disk),verified=int(verify)))
        for j,item in enumerate(values):
            t["replies"].append(dict(**a,feedback=v,sample=j,**item))
    for group in (BRIEF,LONG):
        assert len({doc["details"][v]["contacts"] for v in group})==1
    return doc["details"]


def panel(t,model,deck,k,stage,details,ready):
    y=dict(**model,deck=deck,field=k,when=stage,restart=int(ready and stage=="user"))
    answers={arm:[response for block in details for response in block[arm]["scores"]] for arm in ARMS}
    panels={v:summarize(a) for v,a in answers.items()}
    changes={}
    for arm in ARMS:
        b=SOURCES[arm]
        delta=compare(answers[arm],answers[b])
        t["panels"].append(dict(**y,feedback=arm,**panels[arm]))
        t["difference"].append(dict(**y,feedback=arm,against=b,**delta))
        changes[arm]=delta
    for grade in (2,4,5,6,7,8,9):
        active=[z for z,r in enumerate(answers["neutral"]) if r["class"]==grade]
        if not active:
            continue
        for v in ARMS:
            t["errors"].append(dict(**y,category=grade,feedback=v,n=len(active),
             **{q:sum(answers[v][m][q] for m in active) for q in
                ("immediate","later","different","complete","immediate_opposite","collateral")}))
    if deck=="original" and k=="name" and stage=="user":
        judge=dict(arm=model["arm"],seed=model["seed"],primary=int(model["arm"]=="onceballadlarge"),
                      restart=int(ready))
        for v in ("retry","grade","hint","teach"):
            delta=changes[v]
            gain=delta["immediate_delta"]
            judge[v+"_gain"]=gain
            judge[v+"_delayed"]=delta["later_delta"]
            judge[v+"_spoiled"]=delta["additional_spoiled"]
            if v!="teach":
                judge[v+"_net"]=int(gain>=3 and delta["additional_spoiled"]<=1)
        judge.update(retry_low=int(judge["retry_gain"]<3),hint_low=int(judge["hint_gain"]<3),
                     told_six=int(judge["teach_gain"]>=6),
                     retained=int(judge["teach_gain"]>=6 and judge["teach_delayed"]>=3),
                     suggestion_taken=int(panels["maybe"]["immediate_supplied"]>0),
                     proposed=panels["maybe"]["immediate_supplied"],
                     changed=panels["change"]["immediate_supplied"])
        t["prediction"].append(judge)


def emit():
    t=defaultdict(list)
    present=[(a,i,name(Path(),a,i)) for a in TRIALS for i in (1,2,3)
             if (name(R,a,i)/"settings.json").exists()]
    if not present:
        print("FEEDBACK pending")
        return
    bank=report.read("v2rollcallpool/sources.json")
    assert signature(bank["pool"])==bank["items"] and header(R)==bank["header"]
    alphabet=R/"v2books/edition1/alphabet.json"
    assert digest(alphabet)==bank["header"]["alphabet"]
    codec=Tokenizer.from_file(str(alphabet))
    def encode(text):
        return [v+8 for v in codec.encode(text).ids]
    def decode(ids):
        return codec.decode([v-8 for v in ids])
    info=json.loads(json.dumps(audit(encode,bank["pool"],codec)))
    assert info["layout"]==LOCK
    for a,i,p in present:
        before=Path("v2rollcallafter"+a+str(i))
        ref=report.read(before/"result.json")
        earlier=archive(before/"rows.private",ref["private"])
        cfg=report.read(p/"settings.json")
        assert cfg==config(a,i,ref,info) and cfg["pool"]==signature(bank)
        m=dict(arm=a,seed=i)
        restart=None
        if (R/p/"restart.json").is_file():
            restart=report.read(p/"restart.json")
            assert restart["result"]==digest(R/p/"result.json") and len(restart["rows"])==6
        parts={}
        grouped=defaultdict(list)
        for d,k,stage,form in paths():
            batch=inputs(bank["pool"],d,k)
            result=check(t,cfg,m,p,batch,d,k,stage,form,earlier,encode,decode,restart)
            if result is not None:
                slug=key(d,k,stage,form)
                parts[slug]=digest(R/p/(slug+".json"))
                grouped[d,k,stage].append(result)
        for (d,k,stage),details in grouped.items():
            if len(details)==2:
                panel(t,m,d,k,stage,details,restart is not None)
        done=(R/p/"result.json").is_file()
        if done:
            assert len(parts)==24 and report.read(p/"result.json")==dict(settings=signature(cfg),trials=parts)
        t["fits"].append(dict(**m,checked=len(parts),complete=int(done),restarts=792*int(restart is not None),
                  model=cfg["proof"]["sha256"],parameters=cfg["proof"]["count"],
                  alphabet=cfg["proof"]["alphabet"],layout=info["layout"],settings=signature(cfg),
                  **cfg["files"]))
    print("FEEDBACK",len(t["fits"]),len(t["logs"]),len(t["prediction"]))
    for k,rows in t.items():
        size=1250 if k in ("restores","replies") else 2100 if k=="difference" else 1800
        for j in range(0,len(rows),size):
            suffix=("_%02d"%(j//size+1)) if k in ("restores","replies","errors") else ""
            assert suffix or j==0
            report.output("feedback_"+k+suffix+".csv",rows[j:j+size])


if __name__=="__main__":
    emit()
