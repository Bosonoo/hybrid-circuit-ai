"""Compact audit. Reconstruct coverage from integer spans, keep the actual prose private."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import deskprint as d
import report


def audit(t,h,i,batch,load):
    p=d.folder(h,i,batch)
    if not (p/"settings.json").exists():
        return
    cfg=load(p/"settings.json")
    queries,checks=d.rows(h,i,batch,load)
    assert cfg==dict(protocol=d.lock(),seed=i,batch=batch,checks=checks,code=d.code(),alphabet=d.VOCAB)
    records={}
    for k in d.ALL:
        path=p/(k+".json")
        if not path.exists():
            continue
        x=load(path)
        assert x["config"]==d.digest(p/"settings.json")
        assert set(x["rows"])==set(queries) and x["words"]>=x["turns"]>0
        records[k]=x
        t["sources"].append(dict(seed=i,subset=batch,stream=k,words=x["words"],turns=x["turns"],
                       data=x["source"],receipt=d.digest(path),code=d.signature(cfg["code"])))
    ready=p/"result.json"
    if not ready.exists():
        return
    merged=d.combine(queries,records)
    assert load(ready)==dict(config=d.digest(p/"settings.json"),records=merged,
                 scans={k:d.digest(p/(k+".json")) for k in d.ALL})
    for a,j,u in d.names(batch):
        k=d.key(a,j,u)
        c=checks[k]
        for course,item in merged[k].items():
            n=c["words"]
            assert 0<=item["match12"]<=item["match8"]<=n
            assert item["opening"]+item["later"]==item["match8"]
            t["overlap"].append(dict(actor=a,seed=i,subset=batch,j=j,draw=u,course=course,
                 words=n,ticks=c["ticks"],complete=c["complete"],submitted=c["submitted"],
                 opened=c["opened"],**item,accept=int(course=="wide" and c["complete"] and
                 c["submitted"] and c["opened"]==0 and item["qualified"]),proof=c["input"]))


def emit():
    t=defaultdict(list)
    for i in range(1,4):
        for b in ("first","pair","full","final"):
            audit(t,report.DATA,i,b,lambda p:report.read(p.relative_to(report.DATA)))
    for key,values in t.items():
        report.output("deskprint_"+key+".csv",values)
    print("DESKPRINT",len(t["sources"]),len(t["overlap"]))


if __name__=="__main__":
    emit()
