"""STOWAGE. Verify action histories including all menu reflections and legitimate changes."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from stowage_cases import c,ARMS,TESTS,PANELS,PAIRS,seal,pin
from roundabout_counts import rows,buckets,pack,unpack,mirror
from waystation_counts import grade
from switchplate_counts import changed
FIELDS=("runs","items","steps","timings")


def score(row):
    s,d,k,j=[row[h]for h in ("style","depth","load","j")]
    v=unpack(row["pick"])
    base=grade(s,d,k,j)
    if row["shift"]=="opposite":base=mirror(base)
    assert pack(base)==row["gold"]
    for p in (0,6):
        assert all(v[q+3]==(3-v[q]if v[q]else 0)for q in range(p,p+3))
    ok=[u==t for u,t in zip(v,base,strict=True)]
    earlier=unpack(row["four"])
    initial=unpack(row["control"])
    onset=0
    for u in range(1,7):
        if row[f"h{u}"]!=row[f"baseline{u}"]:
            onset=u
            break
    assert row["pick"]==row["h6"]and row["control"]==row["baseline6"]
    return dict(groups=1,whole=int(all(ok)),active=sum(y and bool(t) for t,y in zip(base,ok)),
                 false=sum(int(v[r]>0 and not base[r])for r in range(12)),
                 missed=sum(int(v[r]==0 and bool(base[r]))for r in range(12)),
                 spoiled=sum(int(earlier[r]==base[r]and not ok[r])for r in range(12)),
                 repaired=sum(int(initial[r]!=base[r]and ok[r])for r in range(12)),
                 lost=sum(int(initial[r]==base[r]and not ok[r])for r in range(12)),
                 **{"first"+str(i):int(onset==i)for i in range(7)})


def total(runs,items,steps,timings):
    original={v["seed"]:v for v in rows("runs","waystation")}
    past={(v["seed"],v["style"],v["depth"],v["load"],v["j"]):v for v in rows("items","waystation")if v["arm"]=="advance"}
    results=buckets(items,"seed")
    time=buckets(timings,"seed")
    trace=buckets(steps,"seed")
    levels=[];change=[];gates=[]
    assert 0<len(runs)==len(results)==len(time)==len(trace)
    for u in runs:
        i=u["seed"]
        assert u["ref"]==original[i]["exam"]and u["deck"]==seal()and u["writer"]==original[i]["writer"]
        assert u["items"]==pin(results[i,])and u["steps"]==pin(trace[i,])and u["timings"]==pin(time[i,])
        group=buckets(results[i,],"style","depth","load","arm","shift")
        starts=buckets(trace[i,],"style","depth","load","arm","shift")
        assert len(group)==len(starts)==(8+2*len(PANELS))*len(ARMS)
        older={x["arm"]:x["old"]for x in time[i,]}
        data={}
        for s,d,k in TESTS:
            for a in ARMS:
                for p in ("initial",*(PANELS if (d,k)==(6,24)else())):
                    key=(s,d,k,a,p)
                    g=group[key]
                    base=group[s,d,k,"advance",p]
                    assert [r["j"]for r in g]==list(range(PAIRS))
                    assert [r["pulse"]for r in starts[key]]==list(range(1,d+1))
                    for x,m in zip(g,base,strict=True):
                        assert all(x[f"baseline{n}"]==m[f"h{n}"]for n in range(1,7))
                        if a=="blank":assert m["bank"]==x["bank"]and m["pick"]==x["pick"]
                        if a=="advance"and p=="initial":
                            old=past[i,s,d,k,x["j"]]
                            assert all(x[t]==old[t]for t in ("bank","pick","four","gold"))
                    data[key]=[score(x)for x in g]
        def panel(a,d,k,p="initial"):return data["plain",d,k,a,p]+data["shift",d,k,a,p]
        def count(a,p):return sum(v["whole"]for v in panel(a,6,24,p))
        def compare(a,b,d=6,k=24):return changed(panel(a,d,k),panel(b,d,k),"whole")
        def hazards(a):return sum(r["false"]for (_,_,_,t,_),g in data.items()if t==a for r in g)
        for a in ARMS:
            for d in c.LENGTH:
                for k in c.WIDTH:
                    for p in ("initial",*(PANELS if (d,k)==(6,24)else())):
                        g=panel(a,d,k,p)
                        levels.append(dict(seed=i,arm=a,depth=d,load=k,shift=p,**{h:sum(v[h]for v in g)for h in g[0]}))
                        change.append(dict(seed=i,arm=a,depth=d,load=k,shift=p,**changed(panel("advance",d,k,p),g,"whole")))
            match=dict(source="target",register="scramble").get(a,"advance")
            prior=older[a]
            b=compare("advance",a)
            delta=b["after"]-b["before"]
            gain=b["after"]-count(match,"initial")
            worst=max(compare("advance",a,4,k)["spoils"]for k in c.WIDTH)
            extra=[count(a,p)for p in PANELS]
            false=hazards(a)
            passed=int(prior==96 and b["after"]>=48 and delta>=12 and worst<=2 and
                       false<=hazards("advance")and min(extra)>=48)
            gates.append(dict(seed=i,arm=a,**b,against=match,diff=gain,four_loss=worst,prior=prior,
                        false=false,echo=extra[0],change=extra[1],returning=extra[2],sufficient=passed,
                        specific=int(passed and gain>=12 and match!="advance")))
    return dict(depth=levels,changes=change,gate=gates)


def verify():
    g=total(*(list(rows(k,"stowage"))for k in FIELDS))
    for k,v in g.items():assert list(rows(k,"stowage"))==v
    for r in g["gate"]:print("STOWAGE",r)


if __name__=="__main__":verify()
