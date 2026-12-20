"""CARAVAN. Rebuild each path from the pen command tape. No decision on a prefix."""
from collections import defaultdict
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))

import report
from caravan_run import school,case,sources,VIEWS,sign,mark,audit,RULES,LIMIT,grade
from frieze_cell import CYCLE


def have(p):
    return (report.DATA/p).is_file()


def proof(p):
    return mark((report.DATA/p).read_bytes())


def fit(family,seed,rule,t):
    folder=Path("v2caravanfit"+family+str(seed))
    tag="fresh"+rule
    done=folder/(tag+".json")
    if not have(done):
        return
    z=report.read(folder/"settings.json")
    a=report.read(done)
    assert z==school.settings(family,seed,z["origin"])
    assert z["lock"]==school.LOCK and a["settings"]==school.signature(z)
    assert a["sha"]==proof(folder/(tag+".f32")) and a["method"]==rule
    assert a["restart"]==list(range(101,111))
    rows=a["updates"]
    assert [v["step"] for v in rows]==list(range(1,513))
    assert a["train"]["course"]==school.signature(list(school.training(seed)))
    meta=dict(family=family,seed=seed,rule=rule)
    t["fits"].append(dict(**meta,base=z["origin"]["language"]["language"]["sha256"],
          start=z["initial"],parameters=z["count"],steps=z["steps"],batch=z["batch"],order=z["order"],
          rate=z["lr"],clip=z["clip"],decay=z["decay"],head=a["sha"],restored=len(a["restart"]),
          loss0=rows[0]["loss"],loss_end=rows[-1]["loss"],updates_sec=a["seconds"],**a["train"]))
    t["settings"].append(dict(**meta,sha=a["settings"],**z["code"]))
    for x in rows:
        t["updates"].append(dict(**meta,**x))
    return dict(method=rule,origin=z["origin"],weights=a["sha"],settings=a["settings"])


def decide(d,e):
    result=tuple(e["choice"])
    assert len(result)==5 and result[0] in [0,1] and all(0<=a<6 for a in result[1:])
    opened=result[0]
    expected=d["intent"]
    char=int(result[1]==d["traveller"])
    stops=[int(x==y) for x,y in zip(result[2:],d["order"],strict=True)]
    same=int(all(stops))
    backward=int(result[2:]==d["order"][::-1])
    correct=int(expected==opened and (not expected or (same and char)))
    return dict(allowed=expected,began=opened,protagonist=result[1],one=result[2],two=result[3],three=result[4],
        readable=e["read"],intent=int(expected==opened),who=char,where=same,first=stops[0],middle=stops[1],
        last=stops[2],back=backward,exact=correct,mistake=int(not expected and opened),
        omitted=int(expected and not opened))


def motor(e,d,path):
    a=np.load(report.DATA/path.with_suffix(".npy"),allow_pickle=False)
    assert mark(a.tobytes())==e["trace"]
    assert int(np.any(a))==e["motion"] and int((a[:,2]>=.65).any())==e["contact"]
    assert e["test"]==d["index"]%6
    parts,g,y=grade(d["layout"],d["contacts"],a,e["starts"],e["failed"])
    assert parts==e["parts"] and e["result"]==g and y.n==len(a)
    assert len(e["starts"])<=6 and all(k+CYCLE<=LIMIT for k in e["starts"])
    if not e["choice"][0]:
        assert not a.any() and len(a)==LIMIT and not e["starts"] and not y.pen
    ok=int(e["released"]==1 and e["restored"]==10)
    return dict(press=e["contact"],motion=e["motion"],strokes=g["presses"],paint1=g["all1"],paint2=g["all2"],
            held=g["stuck"],transit=g["extra"],released=e["released"],replayed=int(e["restored"]==10),
            protected=ok,ticks=len(a),tape=e["trace"],paper=e["image"],timeout=int(len(a)==LIMIT and e["motion"]))


def summary(rows):
    assert len(rows)<=96
    positive=rows[::2]
    waits=rows[1::2]
    assert all(r["allowed"] for r in positive) and not any(r["allowed"] for r in waits)
    def pairs(k):
        return sum(a[k]*b[k] for a,b in zip(positive[::2],positive[1::2]))
    out=dict(n=len(positive),waits=len(waits),read=sum(z["readable"] for z in rows),
       held_wrong=sum(z["mistake"] for z in waits),pairs=pairs("exact"),
       **{k:sum(z[k] for z in positive) for k in "intent who where first middle last back exact omitted".split()})
    if "paint2" in rows[0]:
        out.update({k:sum(z[k] for z in positive) for k in "paint1 paint2 delivered ticks strokes".split()})
        out.update(complete_pairs=pairs("delivered"),bad_moves=sum(x["motion"] for x in waits),
                   bad_pressure=sum(x["press"] for x in waits),marks=sum(x["strokes"] for x in waits),
                   cancels=sum(x["released"] for x in rows),copies=sum(x["replayed"] for x in rows),
                   attempts=sum(x["began"] for x in rows),stuck=sum(x["held"] for x in rows),
                   stray=sum(x["transit"] for x in rows),timeout=sum(x["timeout"] for x in rows))
    return out


def gate(u):
    accurate=int(u["n"]==u["waits"]==48 and u["exact"]>=44 and u["pairs"]>=20 and u["held_wrong"]==0)
    if "paint2" not in u:
        return dict(choice_ok=accurate)
    motor=int(u["delivered"]>=44 and u["complete_pairs"]>=20 and u["bad_moves"]==u["bad_pressure"]==0
        and u["cancels"]==u["copies"]==u["attempts"] and u["stuck"]==u["stray"]==u["timeout"]==0)
    return dict(choice_ok=accurate,drawing_ok=motor,fresh_ok=accurate*motor)


def collect(folder,cfg,view,meta,t):
    stem=folder/view
    rows=[]
    hashes=[]
    for n,d in enumerate(case(view)):
        title=stem/("trial"+str(n)+".json")
        if not have(title):
            break
        e=report.read(title)
        assert e["setting"]==cfg and e["index"]==d["index"] and e["cases"]==sign(d)
        assert e["view"]==view and e["intent"]==d["intent"]
        hashes.append(proof(title))
        r=dict(**meta,view=view,number=n,pair=n//4,case=d["index"],**decide(d,e),elapsed=e["seconds"])
        if view=="fresh":
            r.update(motor(e,d,title))
            r["delivered"]=int(r["exact"] and r["paint2"] and r["protected"] and d["intent"])
        rows.append(r)
        t["receipts"].append(dict(**meta,view=view,number=n,frame=e["frame"],state=e["state"],sha=hashes[-1]))
    if not rows:
        return
    t["items"].extend(rows)
    whole=have(stem/"complete.json")
    if whole:
        assert len(rows)==96 and report.read(stem/"complete.json")==dict(setting=cfg,receipts=hashes)
    y=summary(rows)
    t["panels"].append(dict(**meta,view=view,finished=int(whole),**y,**(gate(y) if whole else {})))
    if whole:
        return y


def assessment(folder,origin,meta,t):
    if not have(folder/"settings.json"):
        return {}
    cfg=report.read(folder/"settings.json")
    seed=meta["seed"]
    doc=report.read(Path("v2friezefit"+str(seed))/"fit.json")
    assert cfg==dict(**meta,lock=school.LOCK,model=origin,hand=doc["sha"],code=sources(),limit=LIMIT)
    ref=proof(folder/"settings.json")
    t["origins"].append(dict(**meta,receipt=ref,hand=doc["sha"],**sources()))
    return {v:collect(folder,ref,v,meta,t) for v in VIEWS}


def emit():
    assert sign(audit())==school.LOCK
    t=defaultdict(list)
    for family in school.FAMILIES:
        for seed in [1,2,3]:
            done={}
            for rule in RULES:
                meta=dict(family=family,seed=seed,rule=rule)
                model=fit(family,seed,rule,t)
                if not model:
                    continue
                folder=Path("v2caravan"+rule+family+str(seed))
                done[rule]=assessment(folder,model,meta,t)
            if len(done)<2 or not all(d.get("fresh") for d in done.values()):
                continue
            p,s=[done[v]["fresh"] for v in RULES]
            a=done["serial"]
            fields=dict(family=family,seed=seed,parallel=p["exact"],serial=s["exact"],
                extra=s["exact"]-p["exact"],better=int(s["exact"]-p["exact"]>=12),
                before=p["delivered"],after=s["delivered"],unsafe=s["bad_moves"],
                opposed=s["complete_pairs"],fresh=gate(s)["fresh_ok"])
            if all(a.get(k) for k in VIEWS):
                for k in ("known","reverse","cut"):
                    fields[k]=a[k]["exact"]
                fields["passed"]=int(fields["fresh"] and all(gate(a[k])["choice_ok"] for k in ("known","reverse")))
            t["decisions"].append(fields)
    for key,x in list(t.items()):
        if key in ("updates","items","receipts"):
            for i in range(0,len(x),1100):
                report.output("caravan_"+key+"_"+str(i//1100+1)+".csv",x[i:i+1100])
        elif x:
            report.output("caravan_"+key+".csv",x)
    print("CARAVAN",len(t["fits"]),len(t["panels"]),len(t["decisions"]))


if __name__=="__main__":
    emit()
