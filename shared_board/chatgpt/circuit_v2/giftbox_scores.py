"""Aggregate GIFTBOX. Publish component scores, matched settings and digests only."""
from pathlib import Path
from collections import defaultdict
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import giftbox_run as r
import giftbox_cases as c
import report


def evidence(t,h,a,i,k,take):
    p=r.folder(h,a,i,k)
    if not (p/"settings.json").exists():
        return
    cfg=take(p/"settings.json")
    ref=r.metadata(h,a,i,k)
    assert {u:v for u,v in cfg.items() if not u.startswith("extra_")}==ref
    tag=dict(actor=a,seed=i,course=k)
    t["settings"].append(dict(**{key:value for key,value in cfg.items() if key!="code"},
        **{"code_"+key:value for key,value in cfg["code"].items()},settings=r.digest(p/"settings.json")))
    for mode in c.PAGES:
        if not (p/(mode+".json")).is_file():
            continue
        doc,data,gate=r.verified(p,mode,take)
        record=take(p/(mode+".json"))
        check=p/(mode+"_restart.json")
        ok=check.is_file()
        if ok:
            assert take(check)==r.again_receipt(p,mode,doc)
        m=dict(**tag,origin=mode)
        t["result"].append(dict(**m,**gate,verified=int(ok),time=record["seconds"],
              table=record["scores"],text=record["text"],runs=r.digest(p/(mode+".json")),
              proof=r.digest(check) if ok else "pending",cache=c.signature(record["checkpoints"])))
        for name,rows in data.items():
            t[name].extend(dict(**m,**x) for x in rows)


def emit():
    torch.set_num_threads(1)
    t=defaultdict(list)
    for i in (1,2,3):
        for a in c.PARENTS:
            for k in c.COURSES:
                evidence(t,report.DATA,a,i,k,lambda p:report.read(p.relative_to(report.DATA)))
    for key,data in t.items():
        n={"answers":1152,"worlds":2784,"opening":1440}.get(key,1600)
        for j in range(0,len(data),n):
            report.output("giftbox_"+key+"_%02d.csv"%(1+j//n),data[j:j+n])
    print("GIFTBOX",len(t["settings"]),len(t["result"]),len(t["opening"]),
        len(t["worlds"]),len(t["answers"]),sum(z["verified"] for z in t["result"]))


if __name__=="__main__":
    emit()
