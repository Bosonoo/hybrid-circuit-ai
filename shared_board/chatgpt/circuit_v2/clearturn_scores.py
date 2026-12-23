"""Publish only numerical CLEARTURN readout comparisons and file receipts."""
from collections import defaultdict
from pathlib import Path
import sys
import math
import re
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import clearturn_run as early
import clearturn_shift as final
from clearturn_cases import SITES,ARMS,panel
from clearturn_run import digest,stamp

H=report.DATA.resolve()


def get(p):
    return report.read(p.relative_to(H))


def output(name,rows):
    if rows:
        for r in rows:
            for v in r.values():
                assert (isinstance(v,(float,int))and math.isfinite(v))or(
                    isinstance(v,str) and re.fullmatch(r"[a-zA-Z0-9_+.=-]{0,80}",v))
        report.output("clearturn_"+name+".csv",rows)


def gather(module,a,i,sets,rows,old):
    folder=module.folder(H,a,i)
    cfg=folder/"settings.json"
    if not cfg.is_file():return
    ok=module is final
    data=get(cfg)
    assert data==module.config(H,a,i,get)
    mark=digest(cfg)
    key=dict(actor=a,seed=i,valid=int(ok),replay=int((folder/"restart.json").exists()))
    stamps=[]
    before=len(rows)
    for j,s in SITES:
        result=module.file(folder,j,s)
        if not result.is_file():continue
        m=get(result)
        assert m["mark"]==mark and m["j"]==j and m["site"]==s
        source=module.sw.file(module.sw.folder(H,a,i),j)
        record=get(source)["score"]
        assert stamp(record)==m["source"]
        count=len(panel(j,s))if s<len(record["actions"])else 0
        assert len(m["cases"])==count
        stamps.append(digest(result))
        for k,v in enumerate(m["cases"]):
            assert (v["k"],v["j"],v["site"])==(k,j,s)
            assert [x["arm"]for x in v["rows"]]==list(ARMS)
            assert v["rows"][1]["ids"]==v["rows"][2]["ids"]
            for x in v["rows"]:
                r=dict(**key,**{u:t for u,t in v.items()if u!="rows"},**x,case=stamps[-1])
                now=a,i,j,s,k,x["arm"]
                if x["arm"] in ("author","live"):
                    test={u:t for u,t in r.items()if u not in ("valid","replay","case")}
                    if not ok:old[now]=test
                    elif now in old:assert test==old[now]
                rows.append(r)
    full=(folder/"result.json").is_file()
    if full:
        assert len(stamps)==3 and get(folder/"result.json")==dict(setup=mark,files=stamps)
    if key["replay"]:
        assert full and get(folder/"restart.json")==dict(summary=digest(folder/"result.json"),sequence=[2,1,0])
    sets.append(dict(**key,settings=mark,proof=data["proved"],pack=data["pack"],design=data["lock"],
                full=int(full),observed=len(stamps),trials=(len(rows)-before)//6))


def emit():
    assert not sys.flags.optimize
    old={}
    rows=[]
    sets=[]
    scores=[]
    conditions=[]
    for module in (early,final):
        for i in (1,2,3):
            for a in final.base.l.FAMILIES:
                gather(module,a,i,sets,rows,old)
    groups=defaultdict(list)
    for r in rows:
        if r["valid"]:
            groups[r["actor"],r["seed"],r["j"],r["site"],r["k"]].append(r)
    for (a,i,j,s,k),g in groups.items():
        author,live,sham,*other=g
        assert len(g)==6 and all(r["path"]==live["path"]for r in g)
        expected=2 if live["kind"]=="quiet"else 1
        route=int(live["plan"]==expected)
        for r in other:
            win=int(live["eligible"] and live["kind"]!="quiet" and route and live["choice"]==1
                    and r["correct"] and not live["correct"])
            loss=int(live["eligible"] and route and live["choice"]==1 and not r["correct"] and live["correct"])
            scores.append(dict(actor=a,seed=i,j=j,site=s,k=k,arm=r["arm"],kind=r["kind"],
                replay=r["replay"],eligible=r["eligible"],raw=author["correct"],live=live["correct"],
                planned=route,destination=live["choice"],opened=live["viewed"],changed=int(live["ids"]!=r["ids"]),
                from_name=live["stale"],to_name=r["stale"],fixed=win,spoiled=loss,
                restored=win*author["correct"],same=r["same"],later=sham["mix"]-sham["initial"]))
    for t in sets:
        if not t["valid"]:continue
        f=[z for z in scores if (z["actor"],z["seed"])==(t["actor"],t["seed"])]
        for arm in ARMS[3:]:
            q=[z for z in f if z["arm"]==arm]
            ack=[z for z in q if z["k"]and z["kind"]=="ok"and z["j"]==12]
            who=[z for z in q if z["k"]and z["kind"]=="name"]
            count=lambda g,k:sum(r[k]for r in g)
            conditions.append(dict(actor=t["actor"],seed=t["seed"],arm=arm,n=len(q),
                replay=t["replay"],repairs=count(q,"fixed"),losses=count(q,"spoiled"),
                original=sum(x["restored"]for x in q if (x["j"],x["site"],x["k"])==(12,1,0)),
                new_ok=len(ack),jobs=count(ack,"planned"),restored=count(ack,"restored"),
                name=count(who,"eligible"),name_loss=count(who,"spoiled"),
                name_gain=count(who,"fixed"),failed_stops=sum(1 for r in q if r["kind"]=="quiet" and not r["planned"]),
                candidate=int(bool(t["replay"]and len(q)==25 and count(ack,"restored")>=2))))
    output("packets",sets)
    output("words",rows)
    output("changes",scores)
    output("decisions",conditions)
    print("CLEARTURN",len(sets),len(rows),len(scores),len(conditions))


if __name__=="__main__":
    emit()
