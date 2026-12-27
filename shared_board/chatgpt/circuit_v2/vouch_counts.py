"""VOUCH. Reconstruct all-four and missed-answer tradeoffs from released counts."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from vouch_cases import ALL,SETS,METHODS,PANELS,pin,case,c
from loom_counts import rows,buckets


def speaking():
    decoded={}
    stubs=buckets([q for q in rows("items","guestbook")if q["arm"]=="settle"],"seed")
    for v in rows("writers","guestbook"):
        if v["arm"]!="settle":continue
        group=stubs[v["seed"],]
        assert v["subjects"]==pin(group)and len(group)==960
        for q in group:
            assert q["target"]==pin(case(q["dataset"],q["panel"],q["j"]))
            decoded[q["seed"],q["dataset"],q["panel"],q["j"]]=q
    return decoded


def total(runs,items):
    starts=buckets(items,"seed")
    assert len(starts)==len(runs)==3
    old=buckets([r for r in rows("runs","nameplate")if r["arm"]=="vary"],"seed")
    assignments=buckets([r for r in rows("items","nameplate")if r["arm"]=="vary"and r["t"]==0],
                        "seed","dataset","panel","j")
    samples=buckets(items,"seed","dataset","panel")
    assert len(samples)==len(ALL)*4*3 and len(items)==len(samples)*48
    parsed=speaking()
    groups=[]
    checks=[]
    linked=[]
    for f in runs:
        i=f["seed"]
        earlier,=old[i,]
        assert pin(starts[i,])==f["items"]and pin(earlier)==f["parent"]
        for d in SETS:
            by={p:samples[i,d,p]for p in ALL}
            for p,block in by.items():
                for j,z in enumerate(block):
                    trial=case(d,p,j)
                    n=trial["first"]
                    assert z["j"]==j and z["target"]==pin(trial)and z["slot"]==c.target(trial)
                    assert z["intro"]==pin(trial["lines"][:n])and z["question"]==pin(trial["lines"][n])
                    assert z["assigned"]==int(p not in ("unknown","replaced"))
                    assert z["chain"]==int(z["depth"]>=2)
                    for metric,val in (("word","out"),("competition","peak"),("oracle","ideal")):
                        assert z[metric]in (0,1)
                        assert z[val]==550000 or z[metric]==int(z[val]>550000)
                    for hop in range(1,5):
                        if hop<=z["depth"]:assert z["read"+str(hop)]>=550000
                        if hop==1+z["depth"]:assert z["read"+str(hop)]<=550000
                    if p in PANELS:
                        x,=assignments[i,d,p,j]
                        assert x["focus"]==z["focus"]and x["site"]==z["site"]and x["depth"]==z["depth"]
            for a,b,g,h in zip(by["meaning"],by["unknown"],by["replaced"],by["reassigned"],strict=True):
                assert a["intro"]==b["intro"]!=g["intro"]==h["intro"]
                assert a["question"]==g["question"]!=b["question"]==h["question"]
            for q in METHODS:
                four=sum(m[q]==r[q]==1 and u[q]==v[q]==0 for m,u,v,r in
                     zip(by["meaning"],by["unknown"],by["replaced"],by["reassigned"],strict=True))
                counts={}
                for p,group in by.items():
                    n=sum(z[q]for z in group)
                    counts[p]=n
                    positive=group[0]["assigned"]
                    correct=n if positive else 48-n
                    groups.append(dict(seed=i,dataset=d,method=q,panel=p,accept=n,correct=correct,
                      site=sum(z["site"]==z["slot"]for z in group),focus=sum(z["focus"]==z["slot"]for z in group),
                      rival=sum(z["stronger"]for z in group)))
                    if p not in PANELS or (i,d,p,0)not in parsed:continue
                    direct=[parsed[i,d,p,j]for j in range(48)]
                    lost=sum(w["both"]and not v[q]for w,v in zip(direct,group))
                    quiet=sum(w["unassigned_response"]and not v[q]for w,v in zip(direct,group))
                    linked.append(dict(seed=i,dataset=d,method=q,panel=p,both=sum(w["both"]for w in direct),
                        lost=lost,unknown=sum(w["unassigned_response"]for w in direct),preventable=quiet))
                safe=max(counts["unknown"],counts["replaced"])<=2
                strong=min(counts[p]for p in PANELS if p!="unknown")>=44
                checks.append(dict(seed=i,dataset=d,method=q,**counts,four=four,
                      stable=int(strong),safe=int(safe),passed=int(safe and strong and four>=36)))
    gates=[]
    for method in METHODS:
        for i in (1,2,3):
            part=[z for z in checks if z["seed"]==i and z["method"]==method]
            assert len(part)==4
            gates.append(dict(seed=i,method=method,
                  **{n:sum(x[n]for x in part)for n in (*ALL,"four","passed")}))
    return dict(summary=groups,checks=checks,gates=gates,direct=linked)


def verify():
    result=total(*(list(rows(n,"vouch"))for n in ("runs","items")))
    for k,v in result.items():assert v==list(rows(k,"vouch"))
    for r in result["gates"]:print("VOUCH",*r.values())


if __name__=="__main__":verify()
