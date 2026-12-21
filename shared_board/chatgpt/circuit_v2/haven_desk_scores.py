"""HAVENDESK. Check all actual submissions, optical forks, adverse effects and physical receipts."""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from haven_desk import (material,folder,settings,COUNT,PLACES,INVENTORY,VIEWS,KIND,
                  MODELS,EVENTS,digest,sig,number,document)
from haven_desk_measure import score,aggregate
from parchment_desk_scores import (fetch,appended,evidence,ok,show_motor,stream)

HOME=report.DATA


def start(q,r,j,key,i,reference):
    stem="start%02d"%(j+COUNT)
    path=q/(stem+".json")
    z=fetch(path)
    a=reference["opened"]
    assert z["setup"]==key and z["source"]==sig(a) and z["j"]==j+COUNT
    assert a["draw"]==z["seed"]==stream("fresh",i,j+COUNT)
    typed=evidence(q,stem,z)["start"]
    x=z["entries"]["start"]
    assert x["visible"]==a["image"] and x["owner"]==a["observed"]
    assert x["first"]==a["route0"] and x["initial"]==a["menu0"]
    same=int(bool(a["ended"] and x["opened"]==0 and x["submitted"] and sig(typed)==a["answer"]))
    assert z["same"]==same and bool(z["cut"])==bool(x["complete"])
    if z["cut"]:
        assert z["cut"]==digest(path.with_suffix(".pt"))
    doc=appended("",x["opened"],x["submitted"],typed)
    assert sig(doc)==z["document"]==x["page_after"] and x["page_before"]==sig("")
    item=number(r,doc)
    exact=int(bool(same and item>=0 and ok(x) and x["first"]==0 and not x["page_calls"]
                 and x["delivery"]["clean"] and not x["delivery"].get("held",0)))
    return doc,x,dict(start=exact,item=item,available=int(bool(z["cut"])),same=same,
               seconds=z["seconds"],proof=digest(path),snapshot=z["cut"])


def verify(q,stem,log,doc,r,item):
    e=log["entries"]
    if not e:
        assert not log["actions"] and not log["answers"]
        return
    assert {"chat","cancel",*EVENTS}<=set(e)
    text=evidence(q,stem,log)
    later={}
    for name in ("chat","cancel",*EVENTS):
        k=e[name]
        later[name]=appended(doc,k["opened"],k["submitted"],text[name])
        assert sig(doc)==k["page_before"] and sig(later[name])==k["page_after"]
    for key in INVENTORY:
        if key not in log["common"]:
            assert not any(key+"_"+v in e for v in VIEWS)
            continue
        paper=later.get(key,doc)
        peer=document(r,key,doc,item) if paper==doc else paper
        lead=e[key+"_own"]
        for view,line in zip(VIEWS,(paper,peer,""),strict=True):
            name=key+"_"+view
            turn=e[name]
            assert turn["page_before"]==sig(line)
            assert turn["page_after"]==sig(appended(line,turn["opened"],turn["submitted"],text[name]))
            assert all(turn[m]==lead[m] for m in ("first","visible","initial","before","appeared"))
            if lead["appeared"]<0:
                assert turn["moved"]==lead["moved"] and turn["output"]==lead["output"]
        if key in log["prediction"]:
            assert lead["first"]==log["prediction"][key]["route"]


def collect(t,a,i,deck):
    q=folder(HOME,a,i)
    if not (q/"settings.json").exists():
        return
    cfg=settings(HOME,a,i,deck)
    assert fetch(q/"settings.json")==cfg
    tag=dict(arm=a,seed=i)
    key=sig(cfg)
    t["settings"].append(dict(**{k:v for k,v in cfg.items() if k not in ("code","policy","probes")},
                     **{"code_"+k:v for k,v in cfg["code"].items()},receipt=digest(q/"settings.json")))
    receipt=[]
    scores=[]
    earlier=fetch(q.parent/"result.json")
    total=replayed=0
    for j,r in enumerate(deck[2]):
        meta=dict(**tag,j=j)
        if not (q/("start%02d.json"%(j+COUNT))).exists():
            return
        original=q.parent/("case%02d.json"%j)
        assert digest(original)==earlier["proof"][j]
        doc,x,opened=start(q,r,j,key,i,fetch(original)["record"])
        t["openings"].append(dict(**meta,**opened))
        show_motor(t,dict(**meta,mode="start"),"start",x)
        result=dict(j=j,opening=opened["proof"])
        variants={}
        for k in KIND:
            stem=k+"%02d"%j
            path=q/(stem+".json")
            if not path.exists():
                return
            z=fetch(path)
            assert (z["setup"],z["actor"],z["j"],z["prior"],z["prompts"])==(key,k,j,opened["proof"],sig(deck[3][j]))
            assert bool(z["entries"])==bool(opened["available"])
            verify(q,stem,z,doc,r,opened["item"])
            variants[k]=score(r,opened,x,z["entries"],z["prediction"])
            result[k]=digest(path)
            total+=len(z["entries"])
            if j in PLACES:
                replayed+=len(z["entries"])
            row=dict(**meta,mode=k)
            for fact,e in z["entries"].items():
                show_motor(t,row,fact,e)
            t["histories"].append(dict(**row,receipt=result[k],seconds=z["seconds"],**variants[k]["stats"]))
            for name in ("cases","roles"):
                for mark,stats in variants[k][name].items():
                    t["individual_"+name].append(dict(**row,event=mark,**stats))
            for mark,old in z["common"].items():
                t["prefix"].append(dict(**row,event=mark,**old))
        scores.append(variants)
        receipt.append(result)
    result=q/"result.json"
    if not result.exists():
        return
    assert fetch(result)==dict(setup=key,receipts=receipt,segments=total)
    replay=int((q/"restart.json").is_file())
    if replay:
        assert fetch(q/"restart.json")==dict(result=digest(result),verified=replayed,openings=list(PLACES))
    table=aggregate(scores)
    for label,rows in table.items():
        if label=="verdict":
            t["verdict"].append(dict(**tag,**rows,segments=total,checked=replayed if replay else 0,
                                     restart=replay,proof=digest(result)))
        else:
            t[label].extend(dict(**tag,**u) for u in rows)


def emit():
    if not any(HOME.glob("v2haven*/desk/settings.json")):
        return
    t=defaultdict(list)
    deck=material(HOME)
    for i in (1,2,3):
        for a in MODELS:
            collect(t,a,i,deck)
    print("HAVENDESK",len(t["openings"]),len(t["histories"]),len(t["motor"]),len(t["verdict"]))
    for k,rows in t.items():
        for j in range(0,len(rows),1100):
            report.output("haven_desk_"+k+"_%02d.csv"%(1+j//1100),rows[j:j+1100])


if __name__=="__main__":
    emit()
