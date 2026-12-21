"""Verify LEAFMARK against REOPEN and the two lexical transfer views."""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import reopen_scores as base
from leafmark_fit import ARMS,folder,digest,sig,read,LESSONS,TOTAL,r,LOCK,freeze
from leafmark_cases import HELD,TESTS
from leafmark_run import sources,grade,verify,TWIN


def fit(t,loc,meta,cfg):
    if not (loc/"practice.json").exists():
        return False
    practice=base.fetch(loc/"practice.json")
    assert practice["true"]["target"]==practice["exchange"]["target"]
    assert all(v["active"]==v["complete"] for v in practice.values())
    fits={}
    for v in ARMS:
        p=loc/v
        if not (p/"result.json").exists():
            continue
        record=base.fetch(p/"result.json")
        assert record["configuration"]==sig([cfg,v])
        assert record["trained"]==digest(p/"parameters.f32")
        assert record["checkpoint"]==digest(p/"restart100.pt")
        assert record["training"]==digest(p/"training.json")
        assert record["lesson"]==digest(loc/"practice.json")
        trace=base.fetch(p/"training.json")
        assert trace[-1]["weights"]==record["trained"]
        assert len(trace)==record["steps"]==TOTAL and record["repeated"]==10
        assert record["ten"]==sig(trace[100:110])
        tag=dict(**meta,arm=v)
        t["fit"].append(dict(**tag,**record,**practice[v]))
        for n,row in enumerate(trace):
            assert row["step"]==n+1
            t["training"].append(dict(**tag,**{k:x for k,x in row.items() if k!="grad"}))
            if row["grad"]:
                t["gradients"].append(dict(**tag,step=n+1,**row["grad"]))
        fits[v]=sig(record)
    if (loc/"result.json").exists():
        assert set(fits)==set(ARMS) and base.fetch(loc/"result.json")==fits
        return True
    return False


def story(t,loc,tag,d,old,setup,real):
    j=d["i"]
    key=("paper" if real else "check")+str(j)
    p=loc/"test"/(key+".json")
    if not p.exists():
        return
    z=base.fetch(p)
    assert z["settings"]==sig(setup) and z["number"]==j and z["original"]==int(real)
    assert z["private"]==digest(p.with_suffix(".private"))
    raw=read(p.with_suffix(".private"))
    meta=dict(**tag,panel="draft" if real else "transfer",case=j)
    if real:
        previous=base.fetch(old/("case%d.json"%j))
        assert previous["prior"]==z["prior"]
        assert previous["eligible"]==z["eligible"]
        assert previous["views"]==z["views"]
        a,b=d["name"],TWIN[j]
        manuscript=(r.parent(base.ROOT,tag["family"],tag["seed"],tag["course"])/
                    ("case%d_draft.private"%j)).read_bytes()
        assert r.digest_text(manuscript.decode("ascii"))==previous["prior"]["paper"]
        text=manuscript.decode("ascii")
        count=z["prior"]["typed"]
        questions=r.QUESTIONS
    else:
        assert z["prior"]["source"]==sig(d)
        a,b=d["a"],d["r"]
        text=d["own"]
        count=1
        questions=HELD
    viewed=z["views"]
    t["visits"].append(dict(**meta,typed=z["prior"]["typed"],eligible=z["eligible"],
          elapsed=z["seconds"],source=digest(p),receipt=z["private"]))
    for mode,row in viewed.items():
        t["views"].append(dict(**meta,view=mode,**row))
    scores={}
    for v in ARMS:
        items=z["replies"][v]
        for label,record in items.items():
            mode,k=label.split("_")
            assert k in {x[0] for x in questions}
            output=raw[v+"_"+label]
            checked=grade(a,b,mode,k,output,record["ended"],text)
            if k=="usual":
                ref=z["direct"][label]
                assert ref["answer"]==r.digest_text(raw["plain_"+label])
                checked["success"]=int(all(record[m]==ref[m] for m in ref))
            if mode=="absent":
                verify(record,previous["replies"][label])
                assert record["spell"]==0
            assert all(record[m]==x for m,x in checked.items())
            t["answers"].append(dict(**meta,arm=v,view=mode,kind=k,**record))
        assert len(items)==sum(len(questions) for x in viewed.values() if x["steps"] or x["frame"]=="")
        score=base.examine(dict(views=viewed,replies=items),dict(typed=count,eligible=z["eligible"]))
        def both(k,field):
            return int(bool(score["qualified"] and all(items[u+"_"+k][field] for u in ("own","altered"))))
        score.update(sources=score["owner"]*score["read"],
            control=both("usual","success") if not real else 0,
            same_blank=items.get("blank_usual",{}).get("success",0),
            no_name=items.get("blank_file",{}).get("unknown",0),
            blank_owner=items.get("blank_owner",{}).get("success",0),
            contains=both("line","mentions"),initial=both("line","starts"),
            ends=both("line","ended"),single=both("line","form"))
        t["cases"].append(dict(**meta,arm=v,**score))
        scores[v]=score
    return scores,digest(p)


def summed(lst,v):
    return {k:sum(record[v][k] for record in lst) for k in lst[0][v]}


def evaluate(t,f,i,c,test):
    loc=folder(base.ROOT,f,i,c)
    if not (loc/"settings.json").exists():
        return
    old=r.directory(base.ROOT,f,i,c)
    cfg=base.fetch(loc/"settings.json")
    tag=dict(family=f,seed=i,course=c)
    assert cfg["reopen"]==digest(old/"result.json") and cfg["seal"]==LOCK
    assert all(tag[k]==cfg[k] for k in tag)
    for k,v in cfg["source"].items():
        assert v==digest(Path(__file__).with_name(k+".py"))
    assert cfg["lessons"]==LESSONS
    t["settings"].append({**{k:v for k,v in cfg.items() if k!="source"},**cfg["source"]})
    if not fit(t,loc,tag,cfg) or not (loc/"test"/"settings.json").exists():
        return
    setup=base.fetch(loc/"test"/"settings.json")
    assert setup["programs"]==sources() and setup["fits"]==digest(loc/"result.json")
    assert setup["transfer"]==sig(test)
    assert setup["original"]==digest(loc/"settings.json")
    sets={}
    refs={}
    for panel,examples in (("draft",r.deck()[0]),("transfer",test)):
        both=[]
        for d in examples:
            pair=story(t,loc,tag,d,old,setup,panel=="draft")
            if not pair:
                continue
            results,key=pair
            both.append(results)
            refs[("paper" if panel=="draft" else "check")+str(d["i"])]=key
        if both:
            sets[panel]={v:summed(both,v) for v in ARMS}
            for v in ARMS:
                t["panels"].append(dict(**tag,panel=panel,arm=v,n=len(both),**sets[panel][v]))
    if not (loc/"test"/"result.json").exists():
        return
    assert len(refs)==4+TESTS and base.fetch(loc/"test"/"result.json")==dict(settings=sig(setup),cases=refs)
    a,b=sets["draft"]["true"],sets["draft"]["exchange"]
    u=sets["transfer"]["true"]
    old_ok=int(a["qualified"]>=3 and a["combined"]>=3 and a["gained"]>=1 and a["lost"]==0)
    gap=a["read"]-b["read"]
    passed=int(old_ok and gap>=2 and u["sources"]>=9 and u["continuation"]>=6 and u["control"]>=11)
    t["decisions"].append(dict(**tag,**a,opposite=b["read"],gap=gap,new_sources=u["sources"],
       continuing=u["continuation"],unrelated=u["control"],earlier=old_ok,passed=passed,
       prediction=int(gap>=1 and u["sources"]>6 and a["combined"]<=1 and u["control"]<TESTS)))


def emit():
    t=defaultdict(list)
    _,test,seal=freeze()
    assert seal==LOCK
    for f in r.FAMILIES:
        for i in (1,2,3):
            for c in r.COURSES:
                evaluate(t,f,i,c,test)
    print("LEAFMARK",len(t["fit"]),len(t["visits"]),len(t["decisions"]))
    for k,rows in t.items():
        for n in range(0,len(rows),1000):
            report.output("leafmark_"+k+"_%02d.csv"%(1+n//1000),rows[n:n+1000])


if __name__=="__main__":
    emit()
