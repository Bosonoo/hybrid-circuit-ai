"""BOOKLIGHT. Provisional spelling and stop signals before the ordinary sampler."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from booklight_run import folder,settings,additional,MODES,FAMILIES,SEAL,l,sig,digest
from leafmark_scores import base

RELATIONS=("owner","file","line","usual")
CHECKS=("first","word","end","enabled","success")


def score(t,meta,z):
    expected=RELATIONS[:3] if meta["panel"]=="draft" else RELATIONS
    flags=z["summary"]
    available=int(flags["eligible"] and flags["typed"] and
                  all(z["views"].get(v,{}).get("legible") for v in ("own","altered")))
    results={}
    for v,values in z["views"].items():
        t["views"].append(dict(**meta,view=v,**values))
    for r in z["trials"]:
        key=r["variant"],r["kind"],r["view"]
        assert key not in results
        assert r["variant"] in MODES and r["kind"] in expected and r["view"] in ("own","altered")
        if r["kind"]!="usual":
            assert r["success"]==r["word"]*r["end"]*r["enabled"]
            assert not r["word"] or (r["terminal"] and r["first"])
            assert r["enabled"]==int(r["gate"]>.5)
        else:
            assert r["success"]==int(r["spell"]==0)
        results[key]=r
        t["cues"].append(dict(**meta,**r))
    if available:
        assert len(results)==2*len(expected)*len(MODES)
    for v in MODES:
        totals={}
        for kind in expected:
            row={}
            for k in CHECKS:
                row[k]=int(bool(available and
                    all(results[v,kind,m][k]==1 for m in ("own","altered"))))
            totals[kind]=row["success"]
            if kind!="usual":
                for k in CHECKS[:-1]:
                    totals[kind+"_"+k]=row[k]
        totals["sources"]=totals["owner"]*totals["file"]
        totals["source_words"]=totals["owner_word"]*totals["file_word"]
        totals["joined"]=totals["sources"]*totals["line"]*totals.get("usual",1)
        t["cases"].append(dict(**meta,variant=v,eligible=available,**totals))
        yield v,dict(eligible=available,**totals)


def decision(t,d,meta,x,variants):
    full,control,words,region=variants
    fresh=d["fresh",full]
    real=d["draft",full]
    new=fresh["sources"]
    base0=d["fresh","host"]["sources"]
    gain=min(new-d["fresh",k]["sources"] for k in ("host",words,region))
    compare=new-d["fresh",control]["sources"]
    held=d["transfer",full]["sources"]
    earlier=d["transfer","host"]["sources"]
    worse=int(min(d["transfer",k]["sources"] for k in (words,region))<held)
    passed=int(gain>=3 and new>=9 and real["sources"]>=3 and fresh["usual"]>=11 and compare>0)
    t["decisions"].append(dict(**meta,variant=full,fresh=new,original=base0,comparison=compare,
        advantage=gain,old=real["sources"],questions=fresh["usual"],transfer=held,
        baseline=earlier,wire=d["fresh",words]["sources"],unit=d["fresh",region]["sources"],
        partial=worse,forecast=int(held-earlier>=6 and new<9 and worse),passed=passed,receipt=x))


def inspect(t,i,c,fresh,transfer):
    loc=folder(base.ROOT,i,c)
    if not (loc/"settings.json").exists():
        return
    cfg=base.fetch(loc/"settings.json")
    assert cfg==settings(base.ROOT,i,c)
    meta=dict(phase=c,seed=i)
    proof={}
    panels={}
    for model,rec in cfg["parents"].items():
        t["settings"].append(dict(**meta,model=model,**rec,tag=sig(cfg),
                     secondary=cfg["coefficients"],panel=cfg["panel"],version=cfg["versions"]))
    for ex,items in (("draft",l.r.deck()[0]),("transfer",transfer),("fresh",fresh)):
        rows=defaultdict(list)
        for d in items:
            j=d["i"]
            key=ex+str(j)
            file=loc/(key+".json")
            if not file.exists():
                continue
            x=base.fetch(file)
            assert x["setting"]==sig(cfg) and x["panel"]==ex and x["index"]==j
            assert x["identity"]==sig(d)
            proof[key]=digest(file)
            tag=dict(**meta,panel=ex,case=j)
            t["files"].append(dict(**tag,**x["summary"],source=proof[key],
                              words=x["lexemes"],vocabulary=x["signature"]))
            for v,r in score(t,tag,x):
                rows[v].append(r)
        for v,records in rows.items():
            out={k:sum(r[k] for r in records) for k in records[0]}
            panels[ex,v]=out
            t["panels"].append(dict(**meta,variant=v,panel=ex,n=len(records),**out))
    if not (loc/"result.json").exists():
        return
    assert base.fetch(loc/"result.json")==dict(setup=sig(cfg),proofs=proof)
    assert len(proof)==28
    checksum=digest(loc/"result.json")
    decision(t,panels,meta,checksum,("native","native_control","letters","field"))
    decision(t,panels,meta,checksum,("other","other_control","other_letters","other_field"))


def emit():
    t=defaultdict(list)
    fresh,k=additional()
    _,test,word=l.freeze()
    assert k==SEAL and word==l.LOCK
    for c in l.r.COURSES:
        for i in (1,2,3):
            inspect(t,i,c,fresh,test)
    print("BOOKLIGHT",len(t["files"]),len(t["cues"]),len(t["decisions"]))
    for k,rows in t.items():
        for n in range(0,len(rows),1200):
            report.output("booklight_"+k+"_%02d.csv"%(1+n//1200),rows[n:n+1200])


if __name__=="__main__":
    emit()
