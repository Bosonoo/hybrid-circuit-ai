"""SCRIPTORIUMR. Regenerate the story evidence and counterfactuals without publishing prose."""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import credit_run as run
import scriptorium_run as detached
import scriptorium_roll_scores as comparison
from scriptorium_roll_scores import branch
from credit_run import (PANEL,ENGINES,PARENTS,CONDITIONS,COURSES,scope,phases,panel,lock,
                            N,LIMIT,verify,proof,digest,signature,named,cases,carry,read)
from scriptorium_engine import SAMPLE
from credit_hold_scores import H,take,Tokenizer
from midstream_cases import clean,exact


def settings(a,i,k,engine,p,codec,t):
    cfg=take(p/"settings.json")
    legacy=k=="reference"
    z=run.control.fitted(H,a,i,"early") if legacy else run.old.fitted(H,a,i,k)
    entry=take(z/"approved.json")
    src=take(z/"settings.json")
    ref=dict(checkpoint=entry["checkpoint"],sha256=entry["flat"],
        count=src["total"],alphabet=src["alphabet"])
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


def contrast(t,a,i,engine,part,before,after):
    # Paired by draw and prompt, allowing different generated names.
    tag=dict(actor=a,seed=i,engine=engine,part=part)
    r0,y0,s0=before
    r1,y1,s1=after
    assert s0["score"]["n"]==s1["score"]["n"]==2*N
    activities=[]
    for x,y in zip(y0,y1,strict=True):
        j=x["j"]
        d=x["draw"]
        assert y["j"]==j and y["draw"]==d
        items=[u[d][j] for u in (r0,r1)]
        names=[named(part,cases(part)[j],v) for v in items]
        repeat=[clean(v["story"]["text"]).count(n.lower()) if n else 0 for v,n in zip(items,names,strict=True)]
        row=dict(j=j,draw=d,same=int(bool(names[0]) and names[0]==names[1]),
              before_repeated=repeat[0],after_repeated=repeat[1],
              before_words=x["words"],after_words=y["words"])
        for z in ("valid","late","late_item","long_done","name","object","role","ready","complete"):
            row["gain_"+z]=int(y[z]>x[z])
            row["loss_"+z]=int(y[z]<x[z])
        activities.append(row)
        t["changes"].append(dict(**tag,**row))
    old=s0["score"]
    new=s1["score"]
    for label in ("valid","late","late_item","long_done","name","object","role","ready","complete"):
        assert new[label]-old[label]==sum(v["gain_"+label]-v["loss_"+label] for v in activities)
    gain=new["late"]-old["late"]
    t["timing"].append(dict(**tag,reference=old["late"],current=new["late"],gain=gain,
         follow=new["name"]-old["name"],late_gate=int(new["late"]>=12 and gain>=4 and new["name"]>=old["name"]),
         ready=new["gate"],complete=new["strict"],before=s0["proof"],after=s1["proof"],
         **{x:sum(y[x] for y in activities) for x in activities[0] if x not in ("draw","j")}))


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
                if "early" not in history:
                    continue
                root=detached.folder(H,a,i,"early",engine)
                if (root/"restart.json").is_file():
                    comparison.settings(a,i,"early",engine,root,codec,defaultdict(list))
                    assert take(root/"restart.json")==detached.proof(root,"early",take)
                    for part in detached.PANEL:
                        before=detached.verify(root,part,take)
                        checks(before[0],codec,part)
                        contrast(t,a,i,engine,part,before,history["early"][part])
                if "reference" in history:
                    contrast(t,a,i,engine,"remix",history["reference"]["remix"],history["early"]["remix"])
    return t


def emit():
    t=evidence()
    for name,batch in t.items():
        for j in range(0,len(batch),590):
            report.output("credit_roll_"+name+"_%02d.csv"%(1+j//590),batch[j:j+590])
    print("SCRIPTORIUMR stories",len(t["settings"]),len(t["done"]),len(t["panels"]),
         len(t["stories"]),len(t["timing"]))


if __name__=="__main__":
    emit()
