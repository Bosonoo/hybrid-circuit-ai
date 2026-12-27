"""FORKLINE. Apply the original GROVER tests with the same answer keys."""
from pathlib import Path
import sys
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_propername_public import table
import test_grover_public as older
from test_roster_public import measure
ARMS=("last","letters","body","gru_body")
ACTIVE=dict(last=10304,letters=11840,body=20608,gru_body=20864)
OUTPUT=("results","stability","rises","conflict","decisions","effects")


def check(t):
    refs={(v["seed"],v["arm"]):v for v in table("grover","fits")}
    earlier={(v["seed"],v["arm"]):v for v in table("grover","results")}
    known=dict(earlier)
    seen=set()
    for a in ARMS:
        kind="gru"if a=="gru_body"else "rc"
        group=defaultdict(list)
        for k in older.INPUT:
            for z in t[k]:
                if z["arm"]==a:group[k].append(dict(z,arm=kind))
        if not group["attempts"]:continue
        older.check(group)
        for fit in group["fits"]:
            i=fit["seed"]
            ref=refs[i,kind]
            assert fit["source"]==ref["again"]and fit["first"]==ref["first"]
            assert fit["active"]==ACTIVE[a]and fit["model"]==kind and len(fit["fixed"])==64
            assert earlier[i,kind]["delayed"]==1
            p=measure("grover",i,a,32000,2,fit["reserved_answers"],fit["reserved"])
            t["conflict"].append(dict(p,model="forkline"))
            seen.add((a,i))
        for k in ("results","stability","rises"):
            t[k].extend(dict(z,arm=a)for z in group[k])
        for v in group["results"]:known[v["seed"],a]=dict(v,arm=a)
        if len(group["results"])==3:
            good=sum(v["delayed"]for v in group["results"])
            assert all(earlier[i,"shuffled"]["reserved"]*10<114*9 for i in (1,2,3))
            t["decisions"].append(dict(arm=a,delayed=good,reliable=int(good==3)))
    assert seen=={(v["arm"],v["seed"])for v in t["fits"]}
    for label,conditions in (("letters",(("rc","body"),("letters","last"))),
                   ("layer",(("rc","letters"),("body","last"))),("gru",(("gru","gru_body"),))):
        if not all((i,k)in known for i in (1,2,3)for q in conditions for k in q):continue
        gains=[(known[i,a],known[i,b])for a,b in conditions for i in (1,2,3)]
        delta=[x["reserved"]-y["reserved"]for x,y in gains]
        okay=all(x["delayed"]and min(x["practice"],y["practice"])>=297 for x,y in gains)
        t["effects"].append(dict(effect=label,count=len(gains),worst=min(delta),total=sum(delta),
                   all_mastered=int(okay),favoured=int(okay and 5*min(delta)>=114)))


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    t=defaultdict(list)
    for k in older.INPUT:t[k]=list(table("forkline",k))
    for x in t["series"]:x["peak"]=float(x["peak"])
    check(t)
    assert t["attempts"]
    for name in OUTPUT:
        rows=list(table("forkline",name))
        if name=="stability":
            for x in rows:x["peak"]=float(x["peak"])
        assert rows==t[name],name
    print("FORKLINE",len(t["fits"]),t["decisions"],t["effects"])
