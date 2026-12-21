"""REMIT. Check use, received evidence, unaided answers and paired effects. No public text."""
from pathlib import Path
from collections import defaultdict
import sys
import math

sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from inset_scores import get,ROOT,filter_results,unpack,SheetAlphabet,ALPHABET
from remit_fit import (all_cases,folder)
from remit_fit import settings as protocol,restore,signature,screen,material,summarize,check_load
from remit_exam import (folder as destination,settings,previous,reference,digest,BODIES,score,
                      VERSIONS,VIEWS,EVENTS,grouped)


def fits(t,i,train,held,stamp):
    p=folder(ROOT,i)
    if not (p/"settings.json").is_file():
        return
    cfg=get(p/"settings.json")
    assert cfg==protocol(i,stamp)
    t["settings"].append(dict(**{k:v for k,v in cfg.items() if k!="code"},
                 **{"code_"+k:v for k,v in cfg["code"].items()},
                 **{"source_"+k:v for k,v in stamp.items() if k!="practice"},
                 **{"practice_"+k:v for k,v in stamp["practice"].items()}))
    keys,index,table=material(ROOT,train,held)
    links={}
    quick={}
    for k in VERSIONS:
        path=p/(k+".json")
        if not path.is_file():
            continue
        x=get(path)
        model=restore(ROOT,i,k,cfg)
        assert x["setup"]==signature(cfg)
        assert x["proof"]["n"]==640 and x["replay"]==1
        assert digest(p/(k+"0100.pt"))==x["early"]
        assert digest(p/(k+"0768.pt"))==x["checkpoint"]
        links[k]=digest(path)
        key=dict(seed=i,policy=k)
        assert x["steps"][-1]["step"]==768 and x["steps"][-1]["weights"]==x["weights"]
        assert all(math.isfinite(u["loss"]) and 0<=u["right"]<=64 for u in x["steps"])
        for step in x["steps"]:
            t["steps"].append(dict(**key,**step))
        t["fits"].append(dict(**key,config=x["setup"],receipt=links[k],step100=x["early"],
                     final=x["checkpoint"],weights=x["weights"],replay=x["replay"],seconds=x["seconds"],
                     **{"trial_"+v:y for v,y in x["proof"].items()}))
        quick[k]=screen(model,keys,table,held)
    if not (p/"result.json").exists():
        return
    z=get(p/"result.json")
    assert len(links)==3 and links==z["links"] and digest(p/"settings.json")==z["config"]
    assert z["results"]==quick and z["verdict"]==summarize(quick)
    for k,r in quick.items():
        for name,rows in r.items():
            t[name].extend(dict(seed=i,policy=k,**u) for u in rows)
    assert len(z["verdict"])==3
    restarted=int((p/"restart.json").is_file())
    if restarted:
        assert get(p/"restart.json")==dict(result=digest(p/"result.json"),checks=3)
    t["screen"].extend(dict(seed=i,replayed=restarted,**u) for u in z["verdict"])


def evidence(t,a,i,codec,port):
    p=destination(ROOT,a,i)
    if not (p/"settings.json").exists():
        return
    cfg=get(p/"settings.json")
    assert cfg==settings(ROOT,a,i)
    lock=digest(p/"settings.json")
    t["optics"].append(dict(**{k:v for k,v in cfg.items() if k not in ("code","versions")},
                              **{"code_"+k:v for k,v in cfg["code"].items()},locked=lock))
    q=ROOT/("v2foldbackfade"+a+str(i))
    prior=get(q/"result.json")
    private=ROOT/("v2longviewfade"+a+str(i))/"untouched.private"
    assert digest(private)==get(q/"settings.json")["outputs"]
    drafts=get(private)
    ref=reference(previous(ROOT,a,i)/"exam",get)
    actual=get(folder(ROOT,i)/"result.json")
    links={}
    proof={}
    for k in VERSIONS:
        sub=p/k
        if not (sub/"contacts.json").exists():
            continue
        key=dict(arm=a,seed=i,policy=k)
        z=get(sub/"contacts.json")
        assert z["config"]==lock and z["totals"]==grouped(z)
        for y in actual["results"][k]["basic"]:
            lines=[v for v in z["evidence"] if (v["role"],v["verb"],v["form"])==
                           (y["group"],y["verb"],y["form"])]
            assert len(lines)==12 and all(abs(x["gate"]-y["vote"])<2.e-5 for x in lines)
        for label in ("evidence","regular","totals"):
            t[label].extend(dict(**key,**row) for row in z[label])
        rows={}
        cont={}
        receipts={}
        for event in EVENTS:
            for src in VIEWS:
                name="insulated_real_"+event+"_"+src
                path=sub/(name+".json")
                if path.exists():
                    rows[name]=unpack(t,key,sub,lock,None,name,True,codec,port)
                    assert get(path)["ordinary"]==prior["states"][event+"_direct"][0]
                    receipts[name]=digest(path)
        for src in (*VIEWS,"blank"):
            tag="real_"+src
            name="next_"+tag
            path=sub/(name+".json")
            if path.exists():
                cont[tag]=unpack(t,key,sub,lock,None,name,False,codec,port)
                receipts[name]=digest(path)
        if not (sub/"result.json").exists():
            continue
        assert len(rows)==4 and len(cont)==3
        proof[k]=signature(rows["insulated_real_change_other"])
        if k=="paired":
            proof["line"]=signature(cont["real_own"])
        y=get(sub/"result.json")
        assert y["receipts"]==receipts and y["contacts"]==digest(sub/"contacts.json") and y["config"]==lock
        links[k]=digest(sub/"result.json")
        data=score(drafts,prior,ref,z,rows,cont)
        assert all(y[field]==v for field,v in data.items())
        filter_results(t,key,data)
        t["effect"].append(dict(**key,**data["summary"],receipt=links[k]))
    if not (p/"result.json").exists():
        return
    assert len(links)==3 and get(p/"result.json")==dict(config=lock,links=links)
    restarted=int((p/"restart.json").exists())
    if restarted:
        assert get(p/"restart.json")==dict(result=digest(p/"result.json"),checks=proof)
    t["decision"].append(dict(arm=a,seed=i,restart=restarted,sets=len(links),finished=digest(p/"result.json"),
          exam=lock,comparisons=3*36*12,questions=3*4*4*12,continuations=3*3*12))


def emit():
    if not any(ROOT.glob("v2remitfit*/settings.json")):
        return
    from tokenizers import Tokenizer
    path=ROOT/"v2books/edition1/alphabet.json"
    assert digest(path)==ALPHABET
    port=SheetAlphabet(path)
    codec=Tokenizer.from_file(str(path))
    t=defaultdict(list)
    practice,held,stamp=all_cases()
    for i in (1,2,3):
        fits(t,i,practice,held,stamp)
        for a in BODIES:
            evidence(t,a,i,codec,port)
    print("REMIT",len(t["fits"]),len(t["screen"]),len(t["effect"]),len(t["decision"]))
    for k,rows in t.items():
        for j in range(0,len(rows),1010):
            report.output("remit_"+k+"_%02d.csv"%(1+j//1010),rows[j:j+1010])


if __name__=="__main__":
    emit()
