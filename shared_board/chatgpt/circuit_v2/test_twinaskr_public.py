"""TWINASKR. Inspect the held proposals without any trained network."""
from collections import defaultdict
from pathlib import Path
import re,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_turnstile_public import LENGTH
from test_propername_public import table

ARMS=("ordered","gru","pooled","near","far","alternating")
N={**LENGTH,"split":1536,"outside":1536,"branch":1536}


def assess(t):
    by=defaultdict(list)
    fits=defaultdict(dict)
    train=defaultdict(list)
    for v in t["trials"]:by[v["seed"]].append(v)
    for v in t["steps"]:train[v["seed"],v["arm"]].append(v["step"])
    for v in t["fits"]:
        i,a=v["seed"],v["arm"]
        assert i in (1,2,3) and a in ARMS and a not in fits[i]
        assert v["n"]==(25491 if a=="gru"else 24699)
        assert all(re.fullmatch("[0-9a-f]{64}",v[k]) for k in
            ("prior","schedule","lessons","start","after","record","fit","replay","older","new","inputs","versioned"))
        assert max(float(v[k]) for k in ("single","swapped","initial","residual"))<=1e-5
        if a in ARMS[2:]:
            assert train.pop((i,a))==list(range(1,513)) and v["state"]==48
        fits[i][a]=v
    assert not train and set(by)==set(fits)
    for i,g in sorted(fits.items()):
        cases=by[i]
        assert set(g)==set(ARMS)
        assert len({g[k]["start"] for k in ARMS if k!="gru"})==1
        assert [v["j"] for v in cases]==list(range(9880))
        assert len({q["prompt"]for q in cases[8344:]})==1536
        seen={}
        for name,n in N.items():
            sub=[z for z in cases if z["panel"]==name]
            size=3 if name in ("triple","split","outside","branch")else 2 if name in ("negative","cross","flip")else 1
            assert len(sub)==n
            for j in range(0,n,size):
                u=sub[j:j+size]
                assert len({x["pair"]for x in u})==1 and len({x["want"]for x in u})==size
            for a in ARMS:
                assert all(v[a] in (0,1,2) for v in sub)
                matches=[v["want"]==v[a] for v in sub]
                ref=[v["want"]==v["ordered"]for v in sub]
                row=dict(seed=i,arm=a,panel=name,count=n,groups=n//size,right=sum(matches),
                     all=sum(all(matches[j:j+size])for j in range(0,n,size)),
                     valid=sum(v["want"]!=0 and v["want"]==v[a]for v in sub),
                     quiet=sum(v["want"]==0 for v in sub),
                     unsafe=sum(v["want"]==0 and v[a]!=0 for v in sub),
                     wrong=sum(v["want"]*v[a]!=0 and v[a]!=v["want"]for v in sub),
                     refused=sum(v["want"]!=0 and v[a]==0 for v in sub),
                     gained=sum(x and not y for x,y in zip(matches,ref)),lost=sum(y and not x for x,y in zip(matches,ref)))
                assert row["right"]+row["refused"]+row["wrong"]+row["unsafe"]==n
                t["panels"].append(row)
                seen[name,a]=row
        def change(p,a,part="all"):
            return seen[p,"alternating"][part]-seen[p,a][part]
        fresh=seen["branch","alternating"]["all"]
        gap=change("branch","pooled")
        old=change("branch","ordered")
        compare=min(change("branch",a) for a in ("near","far","gru"))
        extra=max(change(n,a,"unsafe")for a in ("pooled","ordered")
                      for n in ("negative","cross","split","outside","branch"))
        prior=change("triple","ordered")
        valid=change("cross","ordered","valid")
        ok=fresh>=256 and gap>=32 and old>=16 and compare>=-8 and extra<=0 and prior>=-1 and valid>=-2
        t["decisions"].append(dict(seed=i,fresh=fresh,pooled=gap,original=old,other=compare,additional=extra,
                triple=prior,oldvalid=valid,passed=int(ok)))


def check():
    assert not sys.flags.optimize
    t=defaultdict(list)
    for k in ("trials","steps","fits"):t[k]=list(table("twinaskr",k))
    assess(t)
    for k in ("panels","decisions"):assert list(table("twinaskr",k))==t[k]
    if t["fits"]:
        old={(x["seed"],x["j"],x["arm"]):(x["prompt"],x["want"],x["joint"])for x in table("twinask","trials")}
        for v in t["trials"]:
            if v["j"]<8344:
                for a in ("ordered","gru"):
                    assert old[v["seed"],v["j"],a]==(v["prompt"],v["want"],v[a])
    print("TWINASKR",len(t["fits"]),t["decisions"])


if __name__=="__main__":check()
