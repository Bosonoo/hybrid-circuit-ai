"""Recount BOBSTAY from hashes and aggregate scores. Match the original 96 trials and all withdrawals."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from pilothouse_counts import rows,pin,changes,event,full,selection,buckets,routes,oldvisits,TASKS,SHAPE
from statistics import median
RAW=("models","times","lines","game","review","items","tape")
MODES=("normal","reverse","half","forward")
ASK=TASKS[:4]
REASONS=("matched","silent","opening","early","changed","overrun","unknown")


def sequence(tag,items,by,lines,ref):
    summary=[];details=[]
    prev=buckets(items,"n","key","mode")
    base={(q["n"],q["key"]):q for q in ref if q["kind"]=="route"and q["key"]in ASK}
    forward={(q["n"],q["key"]):q for q in lines if q["kind"]=="route"and q["key"]in ASK}
    assert len(base)==len(forward)==96 and len(prev)==len(items)==384
    for (n,k),r in base.items():
        first,=prev[n,k,"normal"]
        assert r["signature"]==first["signature"]
        for m in MODES:
            q,=prev[n,k,m]
            assert q["known"]==r["internal"]and q["before"]==r["before"]and r["request"]==q["request"]
            assert q["start"]==first["start"]and q["branch"]==first["branch"]and q["spoken"]==first["spoken"]
            assert q["reason"]in REASONS and (q["reason"]=="unknown")==bool(not q["known"])
            if m=="forward"and q["before"]==forward[n,k]["before"]:
                assert q["signature"]==forward[n,k]["signature"]
            stream=by[n,k,m]
            assert len(stream)==q["pieces"]and q["detail"]==pin(stream)
            for j,z in enumerate(stream):
                assert j==z["step"]and z["common"]==int(q["variant"]<0 or j<=q["variant"])
                assert z["win"]>=max(z[u]for u in ("stop","usual"))
                if z["common"]:
                    original=by[n,k,"normal"][j]
                    assert z["same_input"]==original["same_input"]
                    if not j:assert z["state"]==original["state"]
    for m in MODES:
        data=[prev[j,k,m][0]for j in range(24)for k in ASK]
        before=[prev[j,k,"normal"][0]for j in range(24)for k in ASK]
        exact=lambda q:int(q["exact"]and full(q))
        fixes,loss=changes(list(map(exact,before)),list(map(exact,data)))
        def step(q):
            return 1<=q["first"]<q["size"]-1 and q["reason"]in ("changed","early")
        wrong=[x for x in before if step(x)]
        span=[y for y,x in zip(data,before,strict=True)if step(x)]
        def line(y,x):return by[y["n"],y["key"],m][x["first"]]
        contact=[line(y,x)for y,x in zip(span,wrong,strict=True)if y["variant"]<0 or y["variant"]>=x["first"]]
        assert all(z["common"]and z["expected"]>=0 for z in contact)
        summary.append(dict(seed=tag,mode=m,n=len(data),known=sum(q["known"]for q in data),
          exact=sum(map(exact,data)),available=sum(q["known"]and exact(q)for q in data),
          new=sum(1 for a,b in zip(before,data,strict=True)if b["invalid"]and not a["invalid"]),
          repairs=fixes,spoils=loss,invalid=sum(q["invalid"]for q in data),
          different=sum(q["variant"]>=0 for q in data),failed=sum(step(q)for q in data),
          **{k:sum(q["reason"]==k for q in data)for k in REASONS}))
        details.append(dict(seed=tag,mode=m,earlier=len(wrong),prefix=len(contact),
            replaced=sum(map(exact,span)),address=sum(z["winner"]==z["expected"]for z in contact),
            word=sum(z["winner"]==0 for z in contact),stop=sum(z["winner"]==1 for z in contact),
            **{k:round(median(z[k]for z in contact))if contact else 0 for k in ("site","go","more","carry","echo")}))
    return summary,details


def total(t):
    visits=[];slots=[];summary=[];gates=[];pressure=[];delta=[]
    old={k:list(rows(k,"pilothouse"))for k in ("visits","lines","models")}
    for r in t["models"]:
        i=r["seed"]
        def select(a):return [v for v in a if v["seed"]==i]
        def earlier(k):return [v for v in select(old[k])if v["arm"]=="joint"]
        info,=select(old["models"])
        assert info["pack"]==r["package"]and r["n"]==52775357 and r["deck"]==info["deck"]
        tape=select(t["tape"])
        group=buckets(tape,"n","key","mode")
        line=select(t["lines"])
        assert pin(line)==r["turns"]and pin(tape)==r["measured"]and pin(select(t["items"]))==r["exam"]
        assert len(select(t["times"]))==48 and pin(select(t["times"]))==r["hours"]
        s,p=sequence(i,select(t["items"]),group,line,earlier("lines"))
        summary.extend(s)
        pressure.extend(p)
        tag=buckets(line,"kind","n")
        scores=buckets(select(t["game"]+t["review"]),"kind","n")
        assert len(tag)==len(scores)==48
        past=buckets(earlier("visits"),"kind","n")
        prior=buckets(earlier("lines"),"kind","n")
        future={}
        def unsafe(a):
            return [int(x["invalid"]>0 or not x["quiet"]and (x["key"]=="context"or
                     x["key"]in ("cancel","absent")and not x["k"]))for x in a]
        for kind,tasks in (("route",routes()),("old",oldvisits(i))):
            out=[];before=[]
            hazards=[];violations=[]
            for n,x in enumerate(tasks):
                v,=scores[kind,n]
                z,=past[kind,n]
                current=tag[kind,n]
                baseline=prior[kind,n]
                assert [(u["key"],u["k"],u["request"])for u in current]==[(u["key"],u["k"],u["request"])for u in baseline]
                out.append(event(i,"forward",kind,n,current,v,x))
                before.append(z)
                hazards.extend(unsafe(baseline));violations.extend(unsafe(current))
            visits.extend(out)
            current={}
            for k in ("complete","story","follow","cancel","qualified"):
                good,bad=changes([a[k]for a in before],[a[k]for a in out])
                current["won_"+k]=good;current["lost_"+k]=bad
            risk,rescued=changes(hazards,violations)
            delta.append(dict(seed=i,kind=kind,new=risk,fixed=rescued,bad=sum(violations),**current))
            future[kind]=out
        def replies(a):return [z for z in a if z["kind"]=="route"and z["key"]in ASK]
        by=selection(i,"forward",replies(line),replies(earlier("lines")))
        slots.extend(by)
        first=by[-1]
        prior_slot=sum(q["exact"]and full(q)for q in replies(earlier("lines")))
        assert prior_slot==s[0]["exact"]
        outcomes=future["route"];prior_visits=future["old"]
        def count(a,k):return sum(u[k]for u in a)
        quart=count(outcomes,"allfour")
        sets=sum(all(u["qualified"]for u in outcomes[j:j+4])for j in range(0,24,4))
        order=int(first["exact"]>=80 and min(q["exact"]for q in by[:-1])>=18 and quart>=16 and sets>=5)
        later=min(count(outcomes,"follow"),count(prior_visits,"follow"),count(prior_visits,"post"))
        a,b,_,z=s
        narrow=int(z["exact"]>=a["exact"]+12 and z["exact"]>=b["exact"]+8 and z["spoils"]<=2
                   and z["failed"]<=a["failed"]-8 and not z["new"])
        loss=delta[-1]["lost_story"]
        issued=sum(q["new"]for q in delta[-2:])
        violations=sum(q["bad"]for q in delta[-2:])
        gates.append(dict(seed=i,matched=narrow,exact=first["exact"],gain=first["repaired"],lost=first["spoiled"],
                   quartets=quart,groups=sets,route=count(outcomes,"complete"),story=count(prior_visits,"story"),
                   previous=loss,follow=later,introduced=issued,bad=violations,minimum=order,
                   useful=int(narrow and order and later>=22 and not violations and loss<=2)))
    return dict(pressure=pressure,visits=visits,slots=slots,summary=summary,delta=delta,gates=gates)


def verify():
    out=total({k:list(rows(k,"bobstay"))for k in RAW})
    for k,v in out.items():assert list(rows(k,"bobstay"))==v,k
    for r in out["gates"]:print("BOBSTAY",*r.values())


if __name__=="__main__":verify()
