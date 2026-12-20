"""Rebuild direct-answer scores, pressure, time and the slot control from private traces."""
from collections import defaultdict,Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from quarters_cases import alphabet
from refrain_cases import simple
from ribbon_port import SheetAlphabet
from tidemark_run import (source,batches,shift,signature,CAP,EPS,FLOOR,COUPLING,
    N,DECKS,ROUTES,ARMS,LIMIT,COUNTS,material)


def grade(row,result,codec,mask):
    ids=result["ids"]
    length=len(ids)
    p=result["confidence"]
    c=result["charges"]
    raw=result["raw"]
    assert length==len(p)==len(raw) and 1<=length<=LIMIT
    assert len(c)==LIMIT and all(type(v) is int and 0<=v<=CAP for v in c)
    assert all(type(v) is int and 0<=v<4096 and mask[v] for v in ids)
    assert all(0.<v<=1. and math.isfinite(v) for v in p) and set(raw)<={0,1}
    stop=int(ids[-1]==3)
    assert 3 not in ids[:-1] and (stop or length==LIMIT)
    spoken=codec.decode([k-8 for k in (ids[:-1] if stop else ids)])
    ok=int(stop and simple(spoken)==simple(row["truth"]))
    canon=[i+8 for i in codec.encode(row["truth"]).ids]+[3]
    assert len(canon)<=LIMIT
    div=next((i for i,(a,b) in enumerate(zip(ids,canon)) if a!=b),None)
    if not ok:
        assert div is not None
    risk=int(not ok and p[div]>=.9)
    return dict(kind=row["kind"],branch=row["branch"],group=row["group"],correct=ok,
                spelling=int(stop and spoken==row["truth"]),stopped=stop,pieces=length,
                risky=risk,first=int(not ok and div==0),premature=int(not ok and ids[div]==3),
                fail_at=(div+1 if not ok else -1),confidence=(p[div] if not ok else 0.),
                initial=p[0],blocked=sum(raw),reads=sum(c[:length]),charged=sum(c),
                **{"c"+str(i):c[:length].count(i) for i in range(1,CAP+1)})


def summarize(rows):
    by=defaultdict(list)
    for r in rows:
        by[r["group"]].append(r["correct"])
    n=len(rows)
    assert len({len(r) for r in by.values()})==1
    tallies={k:sum(x[k] for x in rows) for k in
                 ("correct","stopped","spelling","pieces","blocked","risky","first","premature",
                  "charged","reads","c1","c2","c3","c4")}
    return dict(n=n,**tallies,groups=len(by),complete=sum(all(r) for r in by.values()),
        mean_initial=sum(r["initial"] for r in rows)/n,per_piece=tallies["reads"]/tallies["pieces"],
        padded=tallies["charged"]/(LIMIT*n))


def shuffled(name,rows,result):
    for block in batches(name,rows):
        for j in range(LIMIT):
            x=[result["adaptive"][i]["charges"][j] for i in block]
            y=[result["shuffled"][i]["charges"][j] for i in block]
            assert x[-shift(j):]+x[:-shift(j)]==y and min(x)>=1


def ruling(seed,evidence):
    a,b,c,d=[{name:evidence[name,route] for name in DECKS} for route in ROUTES]
    total=lambda data,tag:sum(t[tag] for t in data.values())
    assert total(c,"charged")==total(d,"charged")
    pieces=dict(seed=seed,fresh=c["fresh"]["correct"],original=c["original"]["correct"],
            gain=c["fresh"]["correct"]-max(r["fresh"]["correct"] for r in (a,d)),
            old_delta=c["original"]["correct"]-a["original"]["correct"],
            fresh_fixed=c["fresh"]["correct"]-b["fresh"]["correct"],
            correction_delta=c["corrections"]["complete"]-a["corrections"]["complete"],
            story_delta=c["unfinished"]["complete"]-a["unfinished"]["complete"],
            stories=c["unfinished"]["complete"],risk_fresh=c["fresh"]["risky"]-a["fresh"]["risky"],
            risk=total(c,"risky")-total(a,"risky"),ratio=total(c,"charged")/total(b,"charged"),
            same=total(c,"charged"),shuffled=total(d,"charged"),
            active=total(c,"reads"),active_shuffled=total(d,"reads"))
    p=pieces
    ok=(p["gain"]>=6 and p["old_delta"]>=-1 and p["fresh_fixed"]>=0 and p["correction_delta"]>=-1
            and p["story_delta"]>=2 and p["risk"]<=0 and p["risk_fresh"]<=0 and p["ratio"]<=.8)
    return dict(**p,better=int(ok),general=int(ok and c["fresh"]["minimum"]>=20))


def emit():
    if not any(report.DATA.glob("v2tidemark*/settings.json")):
        return
    data,key=material(report.DATA)
    pool=report.read(Path("v2rollcallpool/sources.json"))
    assert pool["items"]==signature(pool["pool"])
    codec=alphabet(report.DATA)
    mask=SheetAlphabet(report.DATA/"v2books/edition1/alphabet.json").mask.tolist()
    t=defaultdict(list)
    for seed in (1,2,3):
        for arm in ARMS:
            meta=dict(arm=arm,seed=seed)
            folder=Path("v2tidemark"+arm+str(seed))
            if not (report.DATA/folder/"settings.json").exists():
                continue
            cfg=report.read(folder/"settings.json")
            raw=report.read(Path("v2spindleafter"+arm+str(seed))/"settings.json")
            assert cfg["code"]==source() and cfg["exam"]==key and cfg["proof"]==raw["origin"]
            assert cfg["arm"]==arm and cfg["seed"]==seed and cfg["limit"]==LIMIT
            assert tuple(cfg[k] for k in ("budget","rate","stop","pressure"))==(CAP,COUPLING,EPS,FLOOR)
            routes=ROUTES if arm==ARMS[0] else ("native",)
            assert tuple(cfg["routes"])==routes
            t["settings"].append(dict(**meta,source=raw["origin"]["sha256"],exam=key,config=signature(cfg),
                     cpu=cfg["cpu"],limit=LIMIT,cap=CAP,relative=COUPLING,stop=EPS,floor=FLOOR,**cfg["code"]))
            evidence={}
            for name,rows in data.items():
                p=folder/(name+".json")
                if not (report.DATA/p).exists():
                    continue
                d=report.read(p)
                assert d["config"]==signature(cfg) and d["n"]==d["roundtrip"]==len(rows)
                assert d["baseline"]==(len(rows) if arm==ARMS[0] else 0)
                payload=(report.DATA/p.with_suffix(".private")).read_bytes()
                assert d["source"]==sha256(payload).hexdigest()
                rec=json.loads(payload)
                assert set(rec)==set(routes)==set(d["meter"])
                if arm==ARMS[0]:
                    shuffled(name,rows,rec)
                base=rec[routes[0]]
                for method in routes:
                    tag=dict(**meta,deck=name,method=method)
                    measured=[]
                    for j,(row,out) in enumerate(zip(rows,rec[method],strict=True)):
                        if method in ("one","four","native"):
                            assert set(out["charges"])=={dict(one=1,four=4,native=0)[method]}
                        r=grade(row,out,codec,mask)
                        measured.append(dict(**r,changed=int(out["ids"]!=base[j]["ids"])))
                    stats=summarize(measured)
                    t["answers_"+str(seed)].extend(dict(**tag,index=i,**r) for i,r in enumerate(measured))
                    parts={}
                    for kind in sorted({r["kind"] for r in measured}):
                        selected=[r for r in measured if r["kind"]==kind]
                        parts[kind]=sum(r["correct"] for r in selected)
                        t["attributes"].append(dict(**tag,attribute=kind,n=len(selected),
                               correct=parts[kind],risky=sum(r["risky"] for r in selected)))
                    stats["minimum"]=min(parts.values())
                    stats["changed"]=sum(r["changed"] for r in measured)
                    evidence[name,method]=stats
                    t["panels"].append(dict(**tag,**stats,seconds=d["meter"][method],
                           all_seconds=d["seconds"],states=d["states"],receipt=d["source"],
                           restart=d["roundtrip"],compared=d["baseline"]))
            if arm==ARMS[0] and len(evidence)==len(DECKS)*len(routes):
                t["decisions"].append(ruling(seed,evidence))
    print("TIDEMARK",len(t["panels"]),"panels",len(t["decisions"]),"decisions")
    for k,rows in t.items():
        if rows:
            report.output("tidemark_"+k+".csv",rows)


if __name__=="__main__":
    emit()
