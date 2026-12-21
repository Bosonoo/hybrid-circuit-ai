"""TURNBACK. Check per-sample short branches and long receipts. No raw text export."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import turnback_short as short
import turnback_page as page
from turnback_finish import score,LABELS
from turnback_page import (fit,previous,reference,digest,BODIES,signature,
                       VERSIONS,VIEWS,EVENTS,grouped,CAP,LENGTH)
from inset_scores import get,ROOT,filter_results,valid,SheetAlphabet,ALPHABET


def mini(t,a,i,deck,policy):
    root=short.folder(ROOT,a,i)
    if not (root/"settings.json").exists():
        return
    cfg=get(root/"settings.json")
    assert cfg==short.settings(ROOT,a,i,deck,policy)
    source=short.src.folder(ROOT,a,i)
    proofs=get(source/"result.json")["proof"]
    key=dict(arm=a,seed=i)
    t["small"].append(dict(locked=digest(root/"settings.json"),
                 **{k:v for k,v in cfg.items() if k not in ("code","policies","fresh")},
                 **{"code_"+k:v for k,v in cfg["code"].items()}))
    records=[]
    versions={k:[] for k in VERSIONS}
    checks=[]
    for j,r in enumerate(deck[2]):
        path=root/("case%02d.json"%j)
        if not path.exists():
            break
        rec=get(path)
        assert rec["config"]==short.sig(cfg) and rec["j"]==j
        assert rec["source"]==proofs[j]==digest(source/path.name)
        prior=get(source/path.name)["record"]
        rows,new=short.recount(prior,rec["record"],j,r,deck[3][j])
        records.extend(rows)
        for k in VERSIONS:
            versions[k].extend(new[k])
        checks.append(digest(path))
        t["files"].append(dict(**key,j=j,prior=proofs[j],trial=checks[-1],seconds=rec["seconds"]))
        t["choices"].extend(dict(**key,**v) for v in rows)
    if not (root/"result.json").exists():
        return
    summary=short.overview(versions,records)
    assert get(root/"result.json")==dict(config=short.sig(cfg),records=short.sig(records),
                                         proof=checks,summary=summary)
    restart=int((root/"restart.json").exists())
    if restart:
        assert get(root/"restart.json")==dict(proof=digest(root/"result.json"),fresh=list(short.RESTART))
    for k,z in summary.items():
        t["selection_"+k].extend(dict(**key,restart=restart,**v) for v in z)


def unpack(t,key,out,lock,name,question,codec,port):
    path=out/(name+".json")
    private=path.with_suffix(".private")
    trace=get(path)
    assert trace["setup"]==lock and digest(private)==trace["words"]
    x=get(private)
    if question:
        assert set(x)=={"prop","name","first","visible"}
        for words in x.values():
            valid(words,codec,port,CAP)
    else:
        valid(x,codec,port,LENGTH)
    decisions=trace["decisions"]
    assert [u["test"] for u in decisions]==(["object","requested","first","visible"] if question else ["continue"])
    for row in decisions:
        assert row["n"]==12 and row["read"]==int(row["current"]>0.)
        assert 0<=row["active"]<=12*row["read"]
        t["requests"].append(dict(**key,stage=name,**row))
    t["receipts"].append(dict(**key,stage=name,sha=digest(path),**{k:v for k,v in trace.items() if k!="decisions"}))
    return x


def evidence(t,a,i,codec,port,policy):
    p=page.folder(ROOT,a,i)
    if not (p/"settings.json").exists():
        return
    cfg=get(p/"settings.json")
    assert cfg==page.config(ROOT,a,i,policy)
    lock=digest(p/"settings.json")
    if (p/"order.json").exists():
        patch=get(p/"order.json")
        assert patch==dict(config=lock,labels=list(LABELS),adapter=digest(Path(__file__).with_name("turnback_finish.py")))
        t["adapter"].append(dict(arm=a,seed=i,settings=lock,receipt=digest(p/"order.json"),code=patch["adapter"]))
    t["optics"].append(dict(**{k:v for k,v in cfg.items() if k not in ("code","versions")},
                              **{"code_"+k:v for k,v in cfg["code"].items()},locked=lock))
    q=ROOT/("v2foldbackfade"+a+str(i))
    prior=get(q/"result.json")
    private=ROOT/("v2longviewfade"+a+str(i))/"untouched.private"
    assert digest(private)==get(q/"settings.json")["outputs"]
    drafts=get(private)
    ref=reference(previous(ROOT,a,i)/"exam",get)
    actual=get(page.fit.folder(ROOT,i)/"result.json")
    links={}
    proof={}
    for k in VERSIONS:
        sub=p/k
        if not (sub/"contacts.json").exists():
            continue
        key=dict(arm=a,seed=i,policy=k)
        z=get(sub/"contacts.json")
        assert z["config"]==lock and z["totals"]==grouped(z)
        for y in actual["results"][k]["phrases"]:
            lines=[v for v in z["evidence"] if (v["role"],v["verb"],v["form"])==
                           (y["topic"],y["verb"],y["j"])]
            assert len(lines)==12 and all(abs(x["gate"]-y["ask"])<5.e-5 for x in lines)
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
                    rows[name]=unpack(t,key,sub,lock,name,True,codec,port)
                    assert get(path)["contact"]==prior["states"][event+"_direct"][0]
                    receipts[name]=digest(path)
        for src in (*VIEWS,"blank"):
            tag="real_"+src
            name="next_"+tag
            path=sub/(name+".json")
            if path.exists():
                cont[tag]=unpack(t,key,sub,lock,name,False,codec,port)
                receipts[name]=digest(path)
        if not (sub/"result.json").exists():
            continue
        assert len(rows)==4 and len(cont)==3
        proof[k+"0"]=signature(rows["insulated_real_change_other"])
        if k=="ordered":
            proof[k+"1"]=signature(cont["real_own"])
        y=get(sub/"result.json")
        assert y["receipts"]==receipts and y["contacts"]==digest(sub/"contacts.json") and y["config"]==lock
        links[k]=digest(sub/"result.json")
        data=score(drafts,prior,ref,z,rows,cont)
        assert all(y[field]==v for field,v in data.items())
        filter_results(t,key,data)
        t["effect"].append(dict(**key,**data["summary"],receipt=links[k]))
    if not (p/"result.json").exists():
        return
    assert len(links)==len(VERSIONS) and get(p/"result.json")==dict(config=lock,links=links)
    restarted=int((p/"restart.json").exists())
    if restarted:
        assert get(p/"restart.json")==dict(result=digest(p/"result.json"),checks=proof)
    t["decision"].append(dict(arm=a,seed=i,restart=restarted,sets=len(links),finished=digest(p/"result.json"),
          exam=lock,comparisons=4*36*12,questions=4*4*4*12,continuations=4*3*12))


def emit():
    if not any(ROOT.glob("v2turnback*/settings.json")):
        return
    from tokenizers import Tokenizer
    path=ROOT/"v2books/edition1/alphabet.json"
    assert digest(path)==ALPHABET
    port=SheetAlphabet(path)
    codec=Tokenizer.from_file(str(path))
    t=defaultdict(list)
    deck=short.src.material(ROOT)
    training=fit.design(ROOT)
    for i in (1,2,3):
        policy=fit.config(i,training[-1])
        for a in BODIES:
            mini(t,a,i,deck,policy)
            evidence(t,a,i,codec,port,policy)
    print("TURNBACK",len(t["files"]),len(t["choices"]),len(t["effect"]),len(t["decision"]))
    for k,rows in t.items():
        for j in range(0,len(rows),1010):
            report.output("turnback_"+k+"_%02d.csv"%(1+j//1010),rows[j:j+1010])


if __name__=="__main__":
    emit()
