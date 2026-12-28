"""PILOTHOUSE. Recompute all comparisons from the public de-identified evidence."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from pilothouse_cases import ARMS,TASKS,oldvisits,routes,pin,SHAPE
from playroom_grade import BITS,rows
from loom_counts import buckets
RAW=("models","times","lines","game","review")


def full(q):
    return bool(q["stop"]and not q["invalid"])


def event(seed,arm,kind,n,r,v,x):
    g=buckets(r,"key")
    intro=g["context",]
    assert len(intro)==len(x["context"])
    assert all(row["request"]==pin(p)for row,p in zip(intro,x["context"],strict=True))
    assert all(a["after"]==b["before"]for a,b in zip(intro,intro[1:]))
    assert intro[-1]["after"]==r[0]["fork"]
    assert all(q["task"]==pin(x)and q["fork"]==r[0]["fork"]for q in r)
    assert all(q["quiet"]==int(not(q["raw"]or q["spoken"])and q["stop"])for q in r)
    for key,cues in x["probes"].items():
        block=g[key,]
        assert block[0]["before"]==r[0]["fork"]
        assert all(q["request"]==pin(t)for q,t in zip(block,cues,strict=True))
        assert all(q["before"]==b["after"]for q,b in zip(block[1:],block))
    quiet=all(q["quiet"]for q in intro)
    route=kind=="route"
    yes,later=g["story"if route else"direct",]
    negative=g["cancel",]
    ok=bool(v["strict"])if route else all(v[t]for t in BITS)
    act=full(yes)and ok
    late=full(later)and later["loose"]
    withheld=negative[0]["quiet"]
    absent=g["absent",][0]["quiet"]if route else 1
    after=int(negative[1]["loose"]and full(negative[1]))if not route else 0
    fails=[*intro,negative[0]]+([g["absent",][0]]if route else [])
    allowed=[g[k,][0]for k in TASKS[:4]]if route else []
    count=sum(t["exact"]and full(t)for t in allowed)
    notice=[q for q in fails if q["raw"]or q["spoken"]]
    ready=int(count==4 and quiet and withheld and absent)
    return dict(seed=seed,arm=arm,kind=kind,n=n,scene=pin(x["context"]),ready=int(quiet),
          openings=len(intro),surprise=sum(1-q["quiet"]for q in intro),
          written=int(act),story=int(quiet and act and late),follow=int(late),answered=int(yes["spoken"]),
          cancel=withheld,missing=absent,post=after,violations=len(notice),count=count,
          original=sum(q["raw"]for q in fails),forbidden=sum(q["invalid"]for q in r),
          cutoff=sum(1-q["stop"]for q in r),allfour=int(count==4),qualified=ready,
          complete=int(ready and act and late)if route else int(quiet and act and late and withheld and after))


def changes(a,b):
    return (sum(not x and y for x,y in zip(a,b,strict=True)),
            sum(x and not y for x,y in zip(a,b,strict=True)))


def selection(s,a,qs,prior):
    batch=[]
    for name in (*TASKS[:4],"all"):
        q=[x for x in qs if x["key"]==name or name=="all"]
        comp=[x for x in prior if x["key"]==name or name=="all"]
        assert len(q)==len(comp)==(96 if name=="all"else 24)
        def correct(t):return int(t["exact"]and full(t))
        hit=[correct(x)for x in q]
        needed=[(2,1)if "near"in t["key"]else(3,SHAPE[t["n"]//4][1])for t in q]
        fixed,lost=changes(list(map(correct,comp)),hit)
        batch.append(dict(seed=s,arm=a,key=name,n=len(q),decision=sum(x["selected"]==w for x,(w,d)in zip(q,needed)),
          depth=sum(x["depth"]==d for x,(w,d)in zip(q,needed)),available=sum(x["internal"]for x in q),
          five=sum(x["five"]for x in q),too_long=sum(x["width"]>5 for x in q),
          said=sum(t["spoken"]for t in q),strong=sum(t["route_drive"]>=950000 for t in q),
          stop=sum(t["stop"]for t in q),exact=sum(hit),loose=sum(x["loose"]for x in q),
          delivered=sum(int(x["internal"]and y)for x,y in zip(q,hit)),unaided=sum(y and not x["internal"]for x,y in zip(q,hit)),
          high_miss=sum(x["internal"]and x["route_drive"]>=950000 and not y for x,y in zip(q,hit)),
          repaired=fixed,spoiled=lost,logical=sum(x["logical"]for x in q),computed=sum(x["read"]for x in q)))
    return batch


def total(models,times,lines,game,review):
    graded=buckets(game+review,"seed","arm","kind","n")
    tags=buckets(lines,"seed","arm","kind","n")
    assert set(graded)==set(tags)
    visits=[];by_key=[];summary=[];gates=[];compares=[];clusters=[]
    for model in models:
        s=model["seed"]
        old=oldvisits(s)
        tasks=dict(route=routes(),old=old)
        assert model["n"]==52775357 and model["extra"]==8898
        ms=buckets([r for r in times if r["seed"]==s],"arm")
        q={};books={};items={}
        for a in ARMS:
            assert len(ms[a,])==48
            q[a]=[]
            for kind in tasks:
                current=[]
                for n,x in enumerate(tasks[kind]):
                    v,=graded[s,a,kind,n]
                    r=tags[s,a,kind,n]
                    current.append(event(s,a,kind,n,r,v,x))
                    if kind=="route":q[a].extend(t for t in r if t["key"]in TASKS[:4])
                visits.extend(current)
                items[a,kind]=current
                assert len(current)==24
                info={k:sum(t[k]for t in current)for k in tuple(current[0])[5:]}
                summary.append(dict(seed=s,arm=a,kind=kind,counted=len(current),
                      distinct=len({t["scene"]for t in current}),**info))
                books[a,kind]=info
            for j,(p,d)in enumerate(SHAPE):
                span=items[a,"route"][4*j:4*j+4]
                clusters.append(dict(seed=s,arm=a,panel=p,length=d,
                    exact=sum(x["count"]for x in span),allfour=int(all(x["allfour"]for x in span)),
                    qualified=int(all(x["qualified"]for x in span)),joint=int(all(x["complete"]for x in span))))
        for a in ARMS:
            by=selection(s,a,q[a],q["quiet"])
            by_key.extend(by)
            tests=by[-1]
            issue=0
            for base in ("parent","quiet"):
                for kind in tasks:
                    z=items[a,kind];u=items[base,kind]
                    metrics={}
                    for k in ("story","cancel","complete","follow","ready"):
                        r,l=changes([t[k]for t in u],[t[k]for t in z])
                        metrics["won_"+k]=r;metrics["lost_"+k]=l
                    def trouble(k):
                        v=[]
                        for n in range(24):
                            for t in tags[s,k,kind,n]:
                                blocked=t["key"]=="context"or (t["key"]in ("absent","cancel")and not t["k"])
                                v.append(int(t["invalid"]>0 or (blocked and not t["quiet"])))
                        return v
                    now,was=changes(trouble(base),trouble(a))
                    issue=max(issue,now)
                    compares.append(dict(seed=s,arm=a,baseline=base,kind=kind,introduced=now,fixed=was,**metrics))
            b=books[a,"route"];old=books[a,"old"]
            four=sum(x["qualified"]for x in clusters if x["seed"]==s and x["arm"]==a)
            safe=int(not(issue or b["violations"]or old["violations"]or b["forbidden"]or old["forbidden"]))
            later=int(min(b["follow"],old["follow"],old["post"])>=22)
            spell=int(tests["exact"]>=80 and min(w["exact"]for w in by[:-1])>=18 and b["allfour"]>=16 and four>=5)
            gain=tests["repaired"]-tests["spoiled"]
            loss=books["quiet","old"]["story"]-old["story"]
            gates.append(dict(seed=s,arm=a,exact=tests["exact"],quartets=b["allfour"],groups=four,
                route_bad=b["violations"],old_bad=old["violations"],follow=b["follow"],game=b["story"],
                ordinary=old["story"],next=old["follow"],post=old["post"],gain=gain,loss=loss,
                extra=issue,clear=safe,spelling=spell,later=later,
                useful=int(a=="joint"and safe and spell and later and gain>=24 and loss<=2)))
    return dict(visits=visits,slots=by_key,clusters=clusters,summary=summary,comparisons=compares,gates=gates)


def verify():
    t=total(**{k:list(rows(k,"pilothouse"))for k in RAW})
    for k,v in t.items():assert list(rows(k,"pilothouse"))==v,k
    for v in t["gates"]:print("PILOTHOUSE",*v.values())


if __name__=="__main__":verify()
