"""BOWLINE. Check each active and inactive proposal and compare against the earlier visits."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from pilothouse_counts import (oldvisits,routes,selection,pin,rows,buckets,changes,TASKS,full)

RAW=("models","times","lines")
MODES=("original","family","root")
ASK=TASKS[:4]


def ok(x):return int(full(x)and x["exact"])


def stop(x):return int(not x["quiet"])


def negative(x):return x["key"]in ("absent","context")or x["key"]=="cancel"and x["k"]==0


def align(r):return r["kind"],r["n"],r["key"],r["k"]


def public(models,times,lines):
    assert models and len({g["seed"]for g in models})==len(models)
    summary=[];gates=[];slots=[];risks=[];traces=[];stories=[]
    for fit in models:
        i=fit["seed"]
        duration=[x for x in times if x["seed"]==i]
        allrows=[x for x in lines if x["seed"]==i]
        assert pin(allrows)==fit["receipts"]and pin(duration)==fit["times"]and len(duration)==96
        assert set((x["kind"],x["n"],x["arm"])for x in duration)=={
            (g,j,m)for g in ("route","old")for j in range(24)for m in MODES[1:]}
        by=buckets(allrows,"arm","kind","n")
        assert len(by)==3*48
        original={align(r):r for r in allrows if r["arm"]=="original"}
        assert len(original)*3==len(allrows)
        for m in MODES:
            active=[];totals=[]
            for kind,tasks in (("route",routes()),("old",oldvisits(i))):
                for n,item in enumerate(tasks):
                    group=by[m,kind,n]
                    keys={"context":item["context"],**item["probes"]}
                    points=buckets(group,"key")
                    assert set(x[0]for x in points)==set(keys)
                    start=points["context",]
                    assert start[0]["before"]=="origin"
                    for key,requests in keys.items():
                        sequence=points[key,]
                        assert len(requests)==len(sequence)
                        for j,(x,prompt)in enumerate(zip(sequence,requests,strict=True)):
                            assert pin(prompt)==x["request"]and x["k"]==j
                            assert x["task"]==pin(item)
                            assert x["before"]==(sequence[j-1]["after"]if j else "origin"if key=="context"else start[-1]["after"])
                            assert x["quiet"]==int(not(x["raw"]or x["spoken"])and x["stop"])
                    def get(s):return points[s,][0]
                    tag=dict(seed=i,arm=m,kind=kind,n=n)
                    bad=[v for v in group if negative(v)]
                    prior=[original[align(v)]for v in bad]
                    fixed,lost=changes(list(map(stop,prior)),list(map(stop,bad)))
                    r=dict(**tag,new=fixed,removed=lost,negative=len(bad),quiet=sum(z["quiet"]for z in bad),
                        attempted=sum(v["raw"]for v in bad),issued=sum(v["spoken"]for v in bad),
                        illegal=sum(v["invalid"]for v in group),timeout=sum(1-v["stop"]for v in group),
                        heard=sum(not v["quiet"]for v in start),withdraw=get("cancel")["quiet"])
                    pos=[v for v in group if v["key"]in ("story","direct")or v["key"]=="cancel"and v["k"]]
                    follow=[v for v in pos if v["k"]]
                    old=[original[align(v)]for v in follow]
                    done=lambda v:int(full(v)and v["loose"])
                    a,b=changes(list(map(done,old)),list(map(done,follow)))
                    r.update(follow=sum(map(done,follow)),better=a,worse=b)
                    story=next(v for v in pos if v["k"]==0)
                    priorstory=original[align(story)]
                    same=all(story[k]==priorstory[k]for k in ("response","raw","spoken","invalid","stop","moves"))
                    r.update(same=int(same))
                    stories.append(dict(**tag,before=priorstory["response"],after=story["response"],
                                        same=int(same),quiet=story["quiet"],words=story["words"]))
                    if kind=="route":
                        q=[get(k)for k in ASK]
                        active.extend(q)
                        r.update(count=sum(map(ok,q)),missing=get("absent")["quiet"])
                    else:r.update(count=0,missing=1)
                    r["ready"]=int(r["count"]==4 and r["negative"]==r["quiet"])
                    risks.append(r);totals.append(r)
            ref=[original[align(v)]for v in active]
            slots.extend(selection(i,m,active,ref))
            def harm(x):return int(bool(x["raw"]or x["spoken"])and not ok(x))
            def add(key):return sum(r[key]for r in totals)
            correct=sum(map(ok,active))
            gain,loss=changes(list(map(ok,ref)),list(map(ok,active)))
            wrong,repair=changes(list(map(harm,ref)),list(map(harm,active)))
            quiet=sum(v["quiet"]for v in active)
            revived=sum(v["quiet"]and ok(q)for v,q in zip(ref,active,strict=True))
            out=[r for r in totals if r["kind"]=="route"]
            pairs=sum(all(r["ready"]for r in out[p:p+4])for p in range(0,24,4))
            for q,v in zip(active,ref,strict=True):
                reason=("right"if ok(q)else"unavailable"if not q["internal"]else"silent"if q["quiet"]else
                    "wrong_start"if not q["lead_ok"]else"early"if q["stop"]and q["pieces"]<q["width"]else
                    "long"if q["pieces"]>q["width"]else"inside")
                traces.append(dict(seed=i,arm=m,n=q["n"],key=q["key"],reason=reason,
                     changed=int(q["before"]!=v["before"]),selected=int(q["selected"]!=v["selected"]),
                     start=int(q["first"]!=v["first"]),strength=q["route_drive"],prior=v["route_drive"],
                     repair=int(not ok(v)and ok(q)),spoiled=int(ok(v)and not ok(q))))
            first=min(z["exact"]for z in slots if z["arm"]==m and z["seed"]==i and z["key"]!="all")
            summary.append(dict(seed=i,arm=m,n=96,internal=sum(x["internal"]for x in active),
                exact=correct,minimum=first,quiet=quiet,revived=revived,gained=gain,loss=loss,
                attempted=sum(map(harm,active)),worse=wrong,recovered=repair,
                quartets=add("ready"),groups=pairs,negative=add("negative"),unwanted=add("attempted"),
                new=add("new"),removed=add("removed"),invalid=add("illegal"),unfinished=add("timeout"),
                same=add("same"),follow=add("follow"),better=add("better"),lost=add("worse")))
        before,after,control=summary[-3:]
        net=after["exact"]-before["exact"]
        lead=after["exact"]-control["exact"]
        safe=int(not after["new"]and not after["invalid"]and after["same"]==48 and not after["lost"])
        effect=int(safe and net>=8 and lead>=5 and after["loss"]<=2 and after["revived"]>=6 and after["worse"]<=1)
        broad=int(not after["unwanted"]and after["exact"]>=80 and after["minimum"]>=18
            and after["quartets"]>=16 and after["groups"]>=5 and not after["unfinished"])
        gates.append(dict(seed=i,net=net,lead=lead,safe=safe,change=effect,absolute=broad,needs_simulation=1))
    return dict(summary=summary,slots=slots,risks=risks,attempts=traces,stories=stories,gates=gates)


def verify():
    t=public(**{k:list(rows(k,"bowline"))for k in RAW})
    for k,v in t.items():assert list(rows(k,"bowline"))==v
    for r in t["summary"]:print("BOWLINE",*r.values())
    for g in t["gates"]:print("BOWLINE criterion",*g.values())


if __name__=="__main__":verify()
