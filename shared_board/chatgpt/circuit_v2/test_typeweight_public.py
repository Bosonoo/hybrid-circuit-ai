"""Recount the actual reweighted exposure and complete free answers from public rows."""
from pathlib import Path
from collections import Counter,defaultdict
import sys,math,re
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_propername_public import table as read
from writelink_totals import OLD,SETS,METRICS,total,select

MIX=("normal","focus","rotate")
NAMES=MIX+("once","gru")


def table(t,i,a):
    ident=dict(seed=i,arm=a)
    rows=select(t,"items",i,a)
    assert len(rows)==(192 if a in MIX else 144)
    for mode in SETS+(("transfer",)if a in MIX else ()):
        x=[z for z in rows if z["form"]==mode]
        start=12*int(mode=="far")
        assert len(x)==48 and {(z["j"],z["d"])for z in x}=={(j,d)for j in range(start,start+12)for d in range(4)}
        for z in x:
            assert z["complete"]==z["event"]*z["job"]*z["hello"]*z["name"]*int(mode=="return")
            assert z["event"]<=min(z[f]for f in ("role","tool","signal","structure","any_stem"))
            assert 0<=z["copied"]<=z["lines"]and 0<=z["shared"]<=z["spans"]
        groups=sum(all(z["event"]for z in x if z["j"]==j)for j in range(start,start+12))
        t["panels"].append(dict(**ident,form=mode,groups=groups,**total(x,METRICS)))
    old=select(t,"old",i,a)
    assert len(old)==96
    scores={}
    for k in OLD:
        q=[z for z in old if z["task"]==k]
        assert len(q)==24 and {z["j"]for z in q}==set(range(24))
        scores[k]=sum(z["exact"]for z in q)
    t["skills"].append(dict(**ident,**scores))


def calculate(t):
    for i in sorted({z["seed"]for z in t["runs"]}):
        have={z["arm"]for z in t["runs"]if z["seed"]==i}
        for a in NAMES:
            if a in have:table(t,i,a)
        if not {"normal","focus"}<=have:continue
        main={v["arm"]:v for v in t["skills"]if v["seed"]==i}
        panels={(v["arm"],v["form"]):v for v in t["panels"]if v["seed"]==i}
        def value(a,f,k):return panels[a,f][k]
        def diff(a,f,k):return value("focus",f,k)-value(a,f,k)
        def rate(a,f):
            return value(a,f,"copied")/max(1,value(a,f,"lines"))
        for a in NAMES:
            if a not in have or a=="focus":continue
            for f in SETS:
                def rows(q):return {(x["d"],x["j"]):x for x in select(t,"items",i,q)if x["form"]==f}
                now,then=rows("focus"),rows(a)
                assert then.keys()==now.keys()
                row=dict(seed=i,against=a,form=f,same=sum(then[z]["fingerprint"]==now[z]["fingerprint"]for z in then))
                for k in ("role","event","tool","signal","name","complete"):
                    row[k+"_won"]=sum(now[z][k]>then[z][k]for z in then)
                    row[k+"_lost"]=sum(now[z][k]<then[z][k]for z in then)
                    assert diff(a,f,k)==row[k+"_won"]-row[k+"_lost"]
                t["changes"].append(row)
        if "rotate"not in have:continue
        roles=min(diff(a,"return","role")for a in ("normal","rotate"))
        events=min(diff(a,"return","event")for a in ("normal","rotate"))
        transfer=value("focus","return","role")-value("focus","transfer","role")
        limit=min([diff("normal",f,"event")for f in SETS[:2]]+
            [diff("normal",f,"name")for f in SETS]+[main["focus"][k]-main["normal"][k]for k in OLD if k!="stop"])
        safe=min(main["focus"]["stop"]-main["normal"]["stop"],
                 min(diff("normal",f,"ended")for f in SETS))
        copied=max(rate("focus",f)-rate("normal",f)for f in SETS)
        ok=min(roles,events,transfer)>=4 and limit>=-1 and safe>=0 and copied<=.03
        full=all(a in have for a in ("once","gru"))
        scores={a:diff(a,"return","event") if a in have else -99 for a in ("once","gru")}
        t["decision"].append(dict(seed=i,events=events,role=roles,transfer=transfer,old=limit,
                stops=safe,copy_ppm=round(1.e6*copied),narrow=int(ok),**scores,
                advantage=int(full and ok and min(scores.values())>=4)if full else -1))


def check():
    assert not sys.flags.optimize
    rows=lambda key:list(read("typeweight",key))
    audit=rows("audit")
    idx={z["seed"]for z in audit}
    assert len(idx)==len(audit) and idx<={1,2,3}
    blocks=rows("lesson")
    for z in audit:
        seq=[r for r in blocks if r["seed"]==z["seed"]]
        assert z["checks"]==110 and z["causal"] and z["posts"]==3968 and len(seq)==z["lessons"]
        assert len({(r["batch"],r["turn"])for r in seq})==len(seq)
        ok=[r for r in seq if r["result"]=="ok"]
        assert len(ok)==z["aligned"]
        assert z["overlap"]==sum(r["overlap"]>0 for r in seq)
        for r in ok:
            L,n=r["length"],r["pieces"]
            old=.5*(int(r["first"]==0)+n/L)
            shift=r["overlap"]/n
            assert 0<=r["first"]<L and n>0
            assert abs(float(r["before"])-old)<1.e-5
            assert abs(float(r["focus"])-.5*(old+1))<1.e-5
            assert abs(float(r["rotate"])-.5*(old+shift))<1.e-5
        assert abs(sum(float(r["before"])for r in ok)/len(ok)-float(z["mean"]))<1.e-9
        for k,a in (("before","overall"),("focus","changed")):
            assert abs(sum(float(r[k])*float(r["total"])for r in ok)/128-float(z[a]))<1.e-9
    fits=rows("fits")
    training=rows("steps")
    assert not fits or (idx=={1,2,3}and all(float(x["mean"])<.1 for x in audit))
    assert len(training)==1034*len(fits)
    trials=defaultdict(list)
    for x in training:
        assert math.isfinite(float(x["loss"]))
        if x["step"]<=2:assert (x["step"]==1)==(float(x["grad"])==0)
        assert abs(float(x["loss"])-float(x["verbal"])-.25*float(x["aux"]))<1.e-5
        trials[x["seed"],x["arm"]].append(x)
    for z in fits:
        seq=trials[z["seed"],z["arm"]]
        assert z["arm"]in NAMES[1:]and z["params"]==(99117 if z["arm"]=="gru"else 99132)
        assert [x["step"]for x in seq]==list(range(1,111))+list(range(101,1025))
        assert seq[100:110]==seq[110:120]
        assert z["start"]!=z["trained"] and re.fullmatch("[a-f0-9]{64}",z["restart"])
    t=defaultdict(list)
    for k in ("items","old","runs"):t[k]=rows(k)
    assert len({(q["seed"],q["arm"]) for q in t["runs"]})==len(t["runs"])
    for row in t["runs"]:
        assert row["seed"]in idx and row["arm"]in NAMES and row["exam"]!=row["replay"]
        if row["arm"]!="normal":assert (row["seed"],row["arm"]) in trials
    original={(x["seed"],x["form"],x["j"],x["d"]):x for x in read("braidr","items") if x["arm"]=="twice"}
    for x in t["items"]:
        if x["arm"]=="normal":
            assert dict(x,arm="twice")==original[x["seed"],x["form"],x["j"],x["d"]]
    calculate(t)
    for k in ("panels","skills","changes","decision"):assert t[k]==rows(k),k
    print("TYPEWEIGHT",len(audit),len(fits),len(t["runs"]),t["decision"])


if __name__=="__main__":
    assert sys.argv[1:]==["--public"]
    check()
