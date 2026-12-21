"""BACKWASH. Re-grade paired frozen answers and verify both directions of full transfer."""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from backwash_run import (config,assessment,decide,digest,EVENTS,PHASES,BODY,PATHS,CAP,SITES)
from longview_scores import SheetAlphabet,ALPHABET


def read(path):
    return report.read(path.relative_to(report.DATA))


def audit(t,tag,reference,original,data,responses,port,codec):
    records=data["models"]
    ids={(x["history"],x["site"],x["from_state"],x["mode"]):x for x in records}
    kinds={x["mode"] for x in records}
    assert len(ids)==len(records)==len(responses)==8*len(kinds)
    assert {"unchanged","all","protected","rest","goal"}<=kinds
    hashes={(x["history"],x["site"]):x for x in data["sites"]}
    for (h,site,side,mode),row in ids.items():
        assert site in SITES[:2] and side in PATHS and h in EVENTS
        code="_".join((h,site,side,mode))
        pair=responses[code]
        assert len(pair)==2 and all(len(v)==12 for v in pair)
        for batch in pair:
            for x in batch:
                assert 0<=len(x["ids"])<=CAP and all(8<=z<4096 and port.mask[z] for z in x["ids"])
                assert x["text"]==codec.decode([k-8 for k in x["ids"]])
                assert x["reason"]==("limit" if len(x["ids"])==CAP else "end")
                assert 0<=x["blocked"]<=min(CAP,len(x["ids"])+1)
        if mode in ("unchanged","all"):
            who=side if mode=="unchanged" else ("own" if side=="direct" else "direct")
            base=h+"_"+who
            assert pair==[original[base]["prop"],original[base]["name"]]
            assert row["input"]==hashes[h,site][who]
            assert reference["states"][base][1:3]==[row["after_prop"],row["after_name"]]
        t["swaps"].append(dict(**tag,**row))
    rows=assessment(records,responses)
    assert rows==data["rows"]
    for k in ("sites","distance","personal","rows"):
        for item in data[k]:
            t[k].append(dict(**tag,**item))
    assert len(data["personal"])==72
    for (h,site),values in hashes.items():
        points=[x for x in data["distance"] if (x["history"],x["site"])==(h,site)]
        bank=sum(x["changed"] for x in points if x["kind"] in ("mutable","rolling","goal"))
        assert bank==sum(x["changed"] for x in data["personal"] if (x["history"],x["site"])==(h,site))
        if site=="before":
            for s in PATHS:
                assert values[s]==reference["states"][h+"_"+s][0]
    totals=defaultdict(list)
    keys=("history","site","from_state","mode")
    for x in rows:
        totals[tuple(x[k] for k in keys)].append(x)
    for key,values in totals.items():
        assert len(values)==12 and {x["j"] for x in values}==set(range(12))
        sums={k:sum(x[k] for x in values) for k in values[0] if k not in keys and k!="j"}
        t["totals"].append(dict(**tag,**dict(zip(keys,key)),**sums))
    assert decide(rows,data["personal"])==data["verdict"]


def emit():
    if not any(report.DATA.glob("v2backwash*/settings.json")):
        return
    from tokenizers import Tokenizer
    alphabet=report.DATA/"v2books/edition1/alphabet.json"
    assert digest(alphabet)==ALPHABET
    port=SheetAlphabet(alphabet)
    codec=Tokenizer.from_file(str(alphabet))
    t=defaultdict(list)
    for i in (1,2,3):
        for a in BODY:
            for v in PHASES:
                suffix=v+a+str(i)
                q=report.DATA/("v2foldback"+suffix)
                p=report.DATA/("v2backwash"+suffix)
                if not (p/"settings.json").exists():
                    continue
                parent=read(q/"settings.json")
                reference=read(q/"result.json")
                cfg=read(p/"settings.json")
                assert cfg==config(q,parent,reference)
                t["settings"].append(dict(**{k:x for k,x in cfg.items() if k!="code"},**cfg["code"]))
                if not (p/"result.json").exists():
                    continue
                z=read(p/"result.json")
                assert z["config"]==digest(p/"settings.json")
                assert z["words"]==digest(p/"answers.private")
                tag=dict(arm=a,seed=i,phase=v)
                audit(t,tag,reference,read(q/"replies.private"),z,read(p/"answers.private"),port,codec)
                t["verdict"].append(dict(**tag,**z["verdict"],seconds=z["seconds"],
                                    cases=z["distinct"],proof=digest(p/"result.json")))
    print("BACKWASH",len(t["settings"]),len(t["verdict"]))
    for k,rows in t.items():
        n=1400
        for j in range(0,len(rows),n):
            report.output("backwash_"+k+"_%02d.csv"%(1+j//n),rows[j:j+n])


if __name__=="__main__":
    emit()
