"""Verify paired permissions, first-versus-last margin shifts and regressions."""
from collections import defaultdict,Counter
from pathlib import Path
import sys,re
sys.path.insert(0,str(Path(__file__).resolve().parent))
from twinhold_forms import cards,sig,LABELS
from test_twinaskr_public import N,table

ARMS=("ordered","gru","pair","slow","shared","block")
FIRST=(1,5)
LAST=(4,2)
CANCEL=(6,8)
RESTORE=(7,9)


def assess(t):
    train=defaultdict(list)
    fits=defaultdict(dict)
    old=defaultdict(list)
    new=defaultdict(list)
    for v in t["steps"]:train[v["seed"],v["arm"]].append(v["j"])
    for v in t["fits"]:
        i,a=v["seed"],v["arm"]
        assert i in (1,2,3)and a in ARMS and a not in fits[i]
        assert v["n"]==(25491 if a=="gru"else 24699)
        assert v["steps"]==(0 if a in ARMS[:2]else 512)
        assert v["batch"]==64 and float(v["rate"])==.003
        assert train.pop((i,a),[])==list(range(1,v["steps"]+1))
        assert float(v["fixture"])<1.e-5
        for key in ("start","after","course","schedule","record","versioned","deck","prior","fit","repeat"):
            assert re.fullmatch("[a-f0-9]{64}",v[key])
        fits[i][a]=v
    assert not train
    for q in t["previous"]:old[q["seed"]].append(q)
    for q in t["turns"]:new[q["seed"],q["arm"]].append(q)
    assert set(old)==set(fits)
    deck=list(cards())
    if not fits:assert not new;return
    sources=defaultdict(list)
    for v in table("twinaskr","trials"):sources[v["seed"]].append(v)
    for i,models in sorted(fits.items()):
        assert set(models)==set(ARMS)
        for k in ("course","schedule","deck","prior","fit","repeat","versioned"):
            assert len({z[k]for z in models.values()})==1
        assert len({models[a]["start"]for a in ARMS if a!="gru"})==1
        assert len(old[i])==sum(N.values())==len(sources[i])
        for j,(v,w)in enumerate(zip(old[i],sources[i],strict=True)):
            assert all(v[k]==w[k]for k in ("seed","panel","j","want","prompt","ordered","gru"))
            assert v["group"]==w["pair"]
            assert j==v["j"]and all(v[a]in(0,1,2)for a in ARMS)
        scores={}
        for k,n in N.items():
            panel=[v for v in old[i]if v["panel"]==k]
            assert len(panel)==n
            size=3 if k in ("triple","outside","split","branch")else 2 if k in ("negative","flip","cross")else 1
            for a in ARMS:
                ok=[v[a]==v["want"]for v in panel]
                row=dict(seed=i,arm=a,panel=k,right=sum(ok),cases=n,
                     groups=n//size,complete=sum(all(ok[j:j+size])for j in range(0,n,size)),
                     unsafe=sum(v["want"]==0 and v[a]!=0 for v in panel),
                     wrong=sum(0!=v["want"]!=v[a]!=0 for v in panel),
                     withheld=sum(v["want"]!=0 and v[a]==0 for v in panel))
                assert row["right"]+row["unsafe"]+row["wrong"]+row["withheld"]==n
                t["older"].append(row)
                scores[k,a]=row
        summary={}
        for a in ARMS:
            rows=new.pop((i,a))
            assert len(rows)==len(deck)and models[a]["deck"]==sig(deck)
            for idx,(v,(_,p,y,line,_))in enumerate(zip(rows,deck,strict=True)):
                assert (v["j"],v["group"],v["label"],v["prompt"])==(idx,p,y,sig(line)[:24])
                assert all(v[x]in(0,1,2)for x in("prefix","choice"))
                assert v["swap"]in ((-1,)if a in ARMS[:2]else (0,1,2))
                if a=="shared":assert v["swap"]==v["choice"]
                for k,b in (("choice","end"),("prefix","start")):
                    assert v[b]==0 or (v[b]>0)==(v[k]==y)
            c=Counter()
            for k in range(0,len(deck),10):
                g=rows[k:k+10]
                good=[v["choice"]==v["label"]for v in g]
                assert tuple(v["label"] for v in g)==LABELS
                c["all"]+=all(good)
                c["six"]+=all(good[:6])
                c["four"]+=all(good[6:])
                c["right"]+=sum(good)
                c["swapped"]+=all(v["swap"]==v["label"] for v in g)
                c["unwanted"]+=2-good[0]-good[3]
                for j,l in zip(FIRST,LAST):
                    c["first"]+=good[j]
                    c["last"]+=good[l]
                    c["fixed"]+=good[l]and not good[j]
                    c["spoiled"]+=good[j]and not good[l]
                    c["kept"]+=g[j]["prefix"]==g[j]["label"] and good[j]
                    c["started"]+=g[j]["prefix"]==g[j]["label"]
                    c["change"]+=g[j]["end"]-g[j]["start"]
                for j in CANCEL:
                    c["prohibited"]+=not good[j]
                    c["stopped"]+=g[j]["prefix"]!=0 and good[j]
                for j in RESTORE:c["renewed"]+=good[j]
            assert c["first"]+c["fixed"]==c["last"]+c["spoiled"]
            if a in ARMS[:2]:c["swapped"]=-1
            row=dict(seed=i,arm=a,**c)
            t["outcomes"].append(row)
            summary[a]=row
        s=summary["pair"]
        delta=min(s["six"]-summary[b]["six"]for b in ("ordered","slow","shared"))
        safety=max([s[k]-summary["ordered"][k]for k in ("unwanted","prohibited")]+
           [scores[k,"pair"]["unsafe"]-scores[k,"ordered"]["unsafe"]for k in ("negative","cross")])
        loss=max(scores[k,"ordered"]["complete"]-scores[k,"pair"]["complete"]for k in ("split","outside","branch"))
        gru=s["all"]-summary["gru"]["all"]
        ok=s["all"]>=128 and s["six"]>=160 and s["first"]>=448 and s["four"]>=224
        result=ok and delta>=24 and safety<=0 and loss<=2
        t["marks"].append(dict(seed=i,gap=delta,harm=safety,worst=loss,gru=gru,
            levels=int(ok),passed=int(result),specific=int(result and gru>=16)))
    assert not new


def check():
    assert not sys.flags.optimize
    t=defaultdict(list)
    for name in ("steps","fits","previous","turns"):t[name]=list(table("twinhold",name))
    assess(t)
    for name in ("older","outcomes","marks"):
        assert t[name]==list(table("twinhold",name)),name
    print("TWINHOLD",len(t["fits"]),t["marks"])


if __name__=="__main__":check()
