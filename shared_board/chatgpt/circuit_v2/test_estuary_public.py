"""Independent recount of paired action evidence and the prespecified screen."""
from collections import defaultdict
from pathlib import Path
import math
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_propername_public import table


def label(x):return x["seed"],x["model"],x["rule"]
def group(t):
    groups=defaultdict(list)
    summary={}
    for q in t["items"]:
        groups[label(q)+(q["trial"],)].append(q)
    number={}
    for k,rows in sorted(groups.items()):
        i,a,b,key=k
        assert len(rows)==128 and {z["j"] for z in rows}==set(range(128))
        tags={z["j"]:z["ok"]for z in rows}
        number[k]=tags
        shot=dict(seed=i,model=a,rule=b,trial=key,n=len(rows))
        for q in "prior proposed ok revert current opposite reached stuck leaks guard released".split():
            shot[q]=sum(z[q]for z in rows)
        assert shot["ok"]<=shot["prior"]and shot["ok"]+shot["revert"]<=shot["prior"]
        summary[k]=shot
    for k,row in summary.items():
        i,a,b,q=k
        base=number[i,a,"base",q]if (i,a,"base",q) in number else number.get((i,a,"chain",q.split("_")[0]+"_8"))
        if base is None:base=number[i,a,"chain",("retain"if q.startswith("retain")else"revise")+"_8"]
        new=number[k]
        row["fixed"]=sum(new[j]>base[j] for j in base)
        row["spoiled"]=sum(new[j]<base[j] for j in base)
        assert row["ok"]==sum(base.values())+row["fixed"]-row["spoiled"]
        t["panels"].append(row)
    for i,a in sorted({k[:2]for k in summary}):
        def val(b,q,r="ok"):return summary[i,a,b,q][r]
        def change(q,b="base",r="ok"):return val("chain",q,r)-val(b,q,r)
        if (i,a,"chain","retain_8")not in summary:continue
        assert val("chain","retain_sham")==val("chain","retain_8")
        assert val("chain","revise_sham")==val("chain","revise_8")
        direct=change("once_0")
        immediate=change("revise_0")
        old=change("retain_8")
        parallel=change("retain_8","parallel")
        one=change("retain_8","oneway")
        harm=change("revise_8","base","revert")
        damage=change("revise_8","base","opposite")
        # Additional stale individual choices are reported with the pair failures.
        pas=int(direct>=-2 and immediate>=-2 and old>=8 and min(parallel,one)>=4 and harm<=2)
        t["decision"].append(dict(seed=i,model=a,direct=direct,immediate=immediate,retain=old,
              parallel=parallel,oneway=one,modes=change("retain_8","modes"),stale=harm,
              opposing_histories=damage,revise=change("revise_8"),
              slow_remove=val("chain","retain_8")-val("chain","retainzero"),
              slow_swap=val("chain","retain_8")-val("chain","retainswap"),
              old_without=val("chain","revise_8")-val("chain","revisezero"),screen=pas))


def check():
    assert not sys.flags.optimize
    get=lambda k:list(table("estuary",k))
    t=defaultdict(list)
    runs=get("runs")
    fits={label(r)for r in runs}
    assert fits and len(fits)==len(runs)
    for z in runs:
        for k in ("source","deck","exam","replay","net","parent","events","states"):
            assert re.fullmatch("[0-9a-f]{64}",z[k])
        assert z["seed"]in (1,2,3)and z["model"]in ("signed","gru")
        assert z["rule"]in ("base","chain","parallel","oneway","modes")
        assert z["levels"]==(32 if z["rule"]=="base"else 128)
        assert 0<=z["clipped"]<=z["operations"]
        if z["rule"]=="base":assert z["parity"]==2
    assert len({z["deck"]for z in runs})==1
    impulse=get("impulse")
    u=[1.,0.,0.,0.]
    times={row["events"]:row for row in impulse}
    assert sorted(times)==[0,1,4,8,16,32,64,128,256]
    for k in range(257):
        if k in times:
            z=times[k]
            assert abs(float(z["fast"])-u[0])<1.e-12
            assert abs(float(z["modes"])-u[0])<1.e-12
            assert abs(float(z["oneway"])-.875**k)<1.e-12
        a,b,c,d=u
        u=[a+(b-a)/8,b+(a-b)/16+(c-b)/32,c+(b-c)/64+(d-c)/128,d+(c-d)/256-d/512]
    t["items"]=get("items")
    seen=defaultdict(set)
    for q in t["items"]:
        key=label(q)
        assert key in fits
        seen[key].add(q["trial"])
        # An outcome word records valid clicks in both layouts of both histories.
        def ones(s):return int(q[s]).bit_count()
        assert 0<=q["actions"]<=15 and 0<=q["valid"]<=15
        assert q["prior"]==int(q["started"]==3)
        assert q["proposed"]==int(q["chosen"]==15)
        assert q["ok"]==int(q["actions"]==15 and q["started"]==3 and q["valid"]==15)
        assert q["revert"]==int(q["actions"]==0 and q["started"]==3 and q["valid"]==15)
        assert q["current"]==ones("actions")and q["reached"]==ones("valid")
        assert q["opposite"]==q["reached"]-q["current"]
        assert 0<=q["released"]<=4 and min(q["leaks"],q["guard"],q["stuck"])>=0
    for k in fits:
        assert len(seen[k])==(23 if k[2]=="chain"else 15)
    group(t)
    for name in ("panels","decision"):
        if t[name]:assert t[name]==get(name)
    print("ESTUARY",len(runs),len(t["items"]),"matched pairs with repetitions",t["decision"])


if __name__=="__main__":
    assert sys.argv[1:]==["--public"]
    check()
