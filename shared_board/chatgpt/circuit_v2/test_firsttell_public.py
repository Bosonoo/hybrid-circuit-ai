"""FIRSTTELL. Recompute primary comparisons, including new and old failures."""
from pathlib import Path
from collections import Counter,defaultdict
import sys,math,re
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_propername_public import table as read
from writelink_totals import OLD,SETS,METRICS,total,select

MIX=("normal","forward","reverse")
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
        if not {"normal","forward"}<=have:continue
        main={v["arm"]:v for v in t["skills"]if v["seed"]==i}
        panels={(v["arm"],v["form"]):v for v in t["panels"]if v["seed"]==i}
        def value(a,f,k):return panels[a,f][k]
        def diff(a,f,k):return value("forward",f,k)-value(a,f,k)
        def rate(a,f):
            return value(a,f,"copied")/max(1,value(a,f,"lines"))
        for a in NAMES:
            if a not in have or a=="forward":continue
            for f in SETS:
                def rows(q):return {(x["d"],x["j"]):x for x in select(t,"items",i,q)if x["form"]==f}
                now,then=rows("forward"),rows(a)
                assert then.keys()==now.keys()
                row=dict(seed=i,against=a,form=f,same=sum(then[z]["fingerprint"]==now[z]["fingerprint"]for z in then))
                for k in ("role","event","tool","signal","name","complete"):
                    row[k+"_won"]=sum(now[z][k]>then[z][k]for z in then)
                    row[k+"_lost"]=sum(now[z][k]<then[z][k]for z in then)
                    assert diff(a,f,k)==row[k+"_won"]-row[k+"_lost"]
                t["changes"].append(row)
        if "reverse"not in have:continue
        roles=min(diff(a,"return","role")for a in ("normal","reverse"))
        events=min(diff(a,"return","event")for a in ("normal","reverse"))
        transfer=value("forward","return","role")-value("forward","transfer","role")
        limit=min([diff("normal",f,"event")for f in SETS[:2]]+
            [diff("normal",f,"name")for f in SETS]+[main["forward"][k]-main["normal"][k]for k in OLD if k!="stop"])
        limit=min(limit,*[diff("normal",f,"role")for f in SETS[:2]],
                  diff("normal","return","job"),diff("normal","return","hello"))
        safe=min(main["forward"]["stop"]-main["normal"]["stop"],
                 min(diff("normal",f,"ended")for f in SETS))
        copied=max(rate("forward",f)-rate("normal",f)for f in SETS)
        ok=min(roles,events,transfer)>=4 and limit>=-1 and safe>=0 and copied<=.03
        full=all(a in have for a in ("once","gru"))
        scores={a:diff(a,"return","event") if a in have else -99 for a in ("once","gru")}
        t["decision"].append(dict(seed=i,events=events,role=roles,transfer=transfer,old=limit,
                stops=safe,copy_ppm=round(1.e6*copied),narrow=int(ok),**scores,
                advantage=int(full and ok and min(scores.values())>=4)if full else -1))


def verify(t):
    checks={}
    batches=defaultdict(list)
    for z in t["exposure"]:batches[z["seed"],z["phase"]].append(z)
    for z in t["cache"]:
        i=z["seed"]
        phase=z["phase"]
        assert i in (1,2,3)and phase in ("check","collect") and (i,phase) not in checks
        checks[i,phase]=z
        assert z["labels"]==z["future"]==z["identity"]==1 and 0<=float(z["gap"])<=.00005
        assert z["n"]==(1 if phase=="check"else 32)
        rows=batches.pop((i,phase))
        assert [v["batch"]for v in rows]==list(range(z["n"]))
        assert sum(v["tape"]for v in rows)==z["pieces"]
        assert sum(v["replies"]for v in rows)==z["answers"]
        for v in rows:
            assert v["forward"]!=v["reverse"]
            assert v["attempts"]==8+v["columns"]+v["boundary"]+v["rejected"]
        if phase=="collect":
            prior=checks[i,"check"]
            assert all(z[k]==prior[k]for k in ("parent","first","last","columns","seed"))
    assert not batches
    steps=defaultdict(list)
    for v in t["steps"]:
        seed=v["seed"]
        steps[seed,v["arm"]].append(v)
        assert math.isfinite(float(v["loss"])) and math.isfinite(float(v["norm"]))
        assert abs(float(v["loss"])-float(v["verbal"])-.25*float(v["aux"]))<.00002
        assert (v["posts"],v["active"])==(48,32)
        if v["step"]==1:assert float(v["grad"])>0
    fits={}
    for z in t["fits"]:
        i,a=z["seed"],z["arm"]
        assert (i,a) not in fits and a in NAMES[1:]
        assert z["features"]==checks[i,"collect"]["source"]
        assert z["params"]==(99117 if a=="gru"else 99132)
        assert re.fullmatch("[0-9a-f]{64}",z["restart"])
        seq=steps.pop((i,a))
        assert [v["step"]for v in seq]==list(range(1,111))+list(range(101,513))
        assert seq[100:110]==seq[110:120]
        assert Counter(v["batch"]for v in seq[:100]+seq[110:])==dict.fromkeys(range(32),16)
        if a!="forward"and (i,"forward")in fits:
            ref=fits[i,"forward"]
            assert z["order"]==ref["order"]
            if a=="reverse":assert z["start"]==ref["start"]
        assert z["start"]!=z["trained"]
        fits[i,a]=z
    assert not steps
    runs={}
    for v in t["runs"]:
        i,a=v["seed"],v["arm"]
        assert a in NAMES and (i,a) not in runs
        runs[i,a]=v
        assert v["writer"]==checks[i,"check"]["parent"] and v["exam"]!=v["replay"]
        if a!="normal":assert fits[i,a]["trained"]==v["drive"]
    # The same old text is graded with the larger practice library.
    past={(v["seed"],v["form"],v["j"],v["d"]):v for v in read("braidr","items")if v["arm"]=="twice"}
    for r in t["items"]:
        if r["arm"]!="normal":continue
        a=past[r["seed"],r["form"],r["j"],r["d"]]
        for k,v in a.items():
            if k in ("copied","shared","exact_copy"):assert r[k]>=v
            elif k!="arm":assert r[k]==v
    calculate(t)


def check():
    assert not sys.flags.optimize
    t=defaultdict(list)
    for k in ("cache","exposure","fits","steps","runs","items","old"):t[k]=list(read("firsttell",k))
    verify(t)
    for k in ("panels","skills","changes","decision"):assert t[k]==list(read("firsttell",k)),k
    print("FIRSTTELL",len(t["cache"]),len(t["fits"]),len(t["runs"]),t["decision"])


if __name__=="__main__":check()
