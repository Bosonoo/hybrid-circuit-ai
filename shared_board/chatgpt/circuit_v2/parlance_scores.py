"""Recount free object decisions after changing just one part of a conversation."""
import json
from collections import defaultdict
from pathlib import Path
from hashlib import sha256
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from parlance_run import (ARMS,SETS,LOCK,INTENTS,MESSAGES,ASKS,CAP,setup,refpath,
                           signature,digest,details,standard,lock)
import report


def total(rows):
    assert [r["index"] for r in rows]==list(range(12))
    assert [r["pair"] for r in rows]==[j//2 for j in range(12)]
    stats={k:sum(r[k] for r in rows) for k in rows[0] if k not in ("index","pair","real","idea")}
    assert sum(stats[k] for k in ("passed","stayed","switched","reversed","rest"))==12
    for k in ("passed","whole"):
        stats[k+"_pairs"]=sum(a[k]*b[k] for a,b in zip(rows[::2],rows[1::2],strict=True))
    stats["robust"]=int(stats["passed"]>=9 and stats["passed_pairs"]>=4 and stats["names"]>=18)
    return stats


def change(original,different):
    zipped=list(zip(original,different,strict=True))
    wins=sum(u["passed"]<v["passed"] for u,v in zipped)
    loss=sum(u["passed"]>v["passed"] for u,v in zipped)
    fewer=sum(u["lure"]-v["lure"] for u,v in zipped)
    return dict(gained=wins,lost=loss,net=wins-loss,lure_drop=fewer,
        notable=int(wins-loss>=4),specific=int(wins-loss>=4 and fewer>=4))


def validate(x,codec,mask):
    ids=x["ids"]
    assert len(ids)<=CAP and all(8<=j<len(mask) and mask[j] for j in ids)
    assert x["reason"]==("limit" if len(ids)==CAP else "end") and 0<=x["blocked"]<=min(CAP,len(ids)+1)
    assert codec.decode([j-8 for j in ids])==x["text"]


def read(t,base,cfg,mode,codec,mask):
    seed=cfg["seed"]
    arm=cfg["arm"]
    meta=dict(arm=arm,seed=seed,mode=mode)
    folder=refpath(arm,seed,mode)
    original=report.read(folder/"settings.json")
    assert cfg["origin"]==original["origin"] and original["raw"]==cfg["noise"]
    record=report.read(folder/(mode+".json"))
    assert record["config"]==digest(report.DATA/folder/"settings.json")
    prior=(report.DATA/folder/(mode+".private")).read_bytes()
    assert sha256(prior).hexdigest()==record["sha256"]
    earlier=json.loads(prior)
    path=base/(mode+".json")
    doc=report.read(path)
    assert doc["source"]==signature(cfg) and doc["mode"]==mode and doc["matched"]==12
    assert doc["prior"]==digest(report.DATA/folder/(mode+".json"))
    raw=(report.DATA/base/(mode+".private")).read_bytes()
    assert sha256(raw).hexdigest()==doc["raw"]
    replies=json.loads(raw)
    assert set(replies)==set(doc["rows"])=={m+"_"+a for m in MESSAGES for a in ASKS}
    assert set(doc["states"])=={"initial"}|{m+"_"+i for m in MESSAGES for i in INTENTS}
    assert all(len(bytes.fromhex(v))==32 for v in doc["states"].values())
    t["receipts"].append(dict(**meta,config=doc["source"],prior=doc["prior"],proof=digest(report.DATA/path),
               raw=doc["raw"],matches=doc["matched"],seconds=doc["seconds"],**doc["states"]))
    same=standard(mode)
    overall=True
    for m in MESSAGES:
        for q in ASKS:
            head=dict(**meta,proposal=m,question=q)
            k=m+"_"+q
            answers=replies[k]
            for act in INTENTS:
                for j,x in enumerate(answers[act]):
                    for v in x.values():
                        validate(v,codec,mask)
                    assert x["ack"]==replies[m+"_"+same][act][j]["ack"]
                    if m==q==same:
                        assert all(x[a]==earlier[j][act+"_"+b] for a,b in
                              (("ack","ack"),("object","prop"),("name","name")))
            r=details(mode,answers)
            assert r==doc["rows"][k]
            stats=total(r)
            if m==q==same:
                assert [a["switch"] for a in record["rows"]]==[a["passed"] for a in r]
            overall=overall and bool(stats["robust"])
            t["panels"].append(dict(**head,**stats))
            t["rows_"+str(seed)].extend(dict(**head,**a) for a in r)
            if (m==same)!=(q==same):
                impact=change(doc["rows"][same+"_"+same],r)
                t["changes"].append(dict(**head,changed="question" if m==same else "proposal",**impact))
    return overall


def emit():
    if not any(report.DATA.glob("v2parlance*/settings.json")):
        return
    from tokenizers import Tokenizer
    from ribbon_port import SheetAlphabet
    file=report.DATA/"v2books/edition1/alphabet.json"
    mask=SheetAlphabet(file).mask.tolist()
    codec=Tokenizer.from_file(str(file))
    assert lock()==LOCK
    t=defaultdict(list)
    for arm in ARMS:
        for i in (1,2,3):
            base=Path("v2parlance"+arm+str(i))
            if not (report.DATA/base/"settings.json").is_file():
                continue
            cfg=report.read(base/"settings.json")
            assert cfg==setup(arm,i,cfg["origin"]) and cfg["origin"]["alphabet"]==digest(file)
            parent=report.read(Path("v2spindleafter"+arm+str(i))/"settings.json")
            assert cfg["origin"]==parent["origin"]
            t["settings"].append(dict(arm=arm,seed=i,lock=LOCK,checkpoint=cfg["origin"]["sha256"],
                     config=signature(cfg),engine=cfg["engine"],noise=cfg["noise"],temperature=cfg["temperature"],
                     cap=CAP,length=cfg["length"],**cfg["source"],**cfg["version"]))
            ok={}
            for mode in SETS:
                if (report.DATA/base/(mode+".json")).is_file():
                    ok[mode]=read(t,base,cfg,mode,codec,mask)
            if len(ok)==len(SETS):
                t["gates"].append(dict(arm=arm,seed=i,**{k:int(v) for k,v in ok.items()},
                                      passed=int(all(ok.values()))))
    for arm in ARMS:
        for k in ("plan_choice","swap_choice","choice_plan","choice_label"):
            match=[a for a in t["changes"] if a["arm"]==arm and a["mode"]=="xlong"
                   and a["proposal"]+"_"+a["question"]==k]
            if len(match)==3:
                assert {m["seed"] for m in match}=={1,2,3}
                t["diagnosis"].append(dict(arm=arm,condition=k,
                    net_min=min(m["net"] for m in match),lure_drop_min=min(m["lure_drop"] for m in match),
                    reliable=int(all(m["notable"] for m in match)),
                    specific=int(all(m["specific"] for m in match))))
    print("PARLANCE",len(t["receipts"]),"histories of 12",len(t["panels"]),"panels")
    for k,rows in t.items():
        if rows:
            report.output("parlance_"+k+".csv",rows)


if __name__=="__main__":
    emit()
