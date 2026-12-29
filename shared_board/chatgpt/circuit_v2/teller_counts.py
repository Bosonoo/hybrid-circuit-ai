"""TELLER. Recompute causal changes on the fixed observations, stratified by history."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from loom_counts import buckets, rows
from intermission_cases import deck, optical, pin

HELD=("account","facts","withdraw")
BOTH=("native","both")
TESTS=("native","same","relay","advance","both")


def pair(k,a,b):
    assert a["mode"]=="native"
    for s in ("request","before","k","n","role","goal","solo","gaps","margin","quality","trace","site","selected",
              "confidence","quiet_drive","route_drive","exam","repeat"):
        assert a[s]==b[s],s
    if b["mode"]=="same":
        assert dict(a,mode="same")==b
    key="quiet"if k=="quiet"else"exact"
    x,y=a[key],b[key]
    return dict(before_ok=x,correct=y,repair=(1-x)*y,spoil=x*(1-y),difference=y-x,
        first_new=int(a["initial"]!=b["initial"]),raw_new=int(a["proposal"]!=b["proposal"]),
        changed=int(a["sequence"]!=b["sequence"]),winner=int(a["branch"]!=b["branch"]),
        ordinary=int(b["branch"]==0),spelling=int(b["branch"]==7),stopped=b["stop"],invalid=b["invalid"],
        spoke=b["spoken"],attempted=b["raw"],good_margin=int(b["margin"]>1))


def summarize(items,old):
    data=buckets(items,"n","k")
    result=[]
    assert len(data)==len(old)
    for n in optical():
        for k,(role,line)in enumerate(deck(1)[n]["turns"]):
            xs=data[n,k]
            base=xs[0]
            signed=old[n,k]
            assert all(signed[j]==base[j]for j in ("role","signature","branch","request","exact","quiet","response"))
            assert base["role"]==role and pin(line)==base["request"]
            assert base["exam"]==base["repeat"]
            assert all(0<=base[j]<=3600000 for j in ("ms","again"))
            family="quiet"if role in HELD else role
            expected=TESTS if role=="route"else ("native",) if role=="story"else BOTH
            assert tuple(x["mode"]for x in xs)==expected
            if role=="story":continue
            for x in xs:
                val=pair(family,base,x)
                result.append(dict(n=n,k=k,family=family,mode=x["mode"],**val))
    return result


def aggregate(jobs,items):
    by=buckets(items,"seed","arm","side")
    assert len(by)==len(jobs)>0
    groups=buckets(jobs,"seed","arm")
    cases=[];summary=[];effects=[]
    past={name:{(r["seed"],r["arm"],r["n"],r["k"]):r for r in rows("speech",name)}
          for name in ("openhouse","worksheetprior")}
    for (i,a),data in groups.items():
        assert i==1 and a in ("reading","pupil")
        left,right=data
        assert (left["side"],right["side"])==("original","adapted")
        assert left["author"]==right["other"] and right["author"]==left["other"]
        assert left["current"]==right["replace"] and left["later"]==right["updated"]
        assert left["replace"]==right["current"] and left["updated"]==right["later"]
        assert left["relay"]==right["relay"]>0 and left["advance"]==right["advance"]>0
        subsets={}
        for job in data:
            side=job["side"]
            who="parent"if side=="original"else a
            raw=by[i,a,side]
            assert job["items"]==pin(raw) and job["exam"]==job["repeat"]
            ref=past["worksheetprior"if who=="reading"else"openhouse"]
            old={(n,k):z for (seed,arm,n,k),z in ref.items()if(seed,arm)==(i,who)}
            tag=dict(seed=i,arm=a,side=side)
            x=summarize(raw,old)
            cases.extend(dict(**tag,**z)for z in x)
            subsets[side]=buckets(x,"family","mode")
            for (family,mode),v in subsets[side].items():
                assert len(v)==(52 if family=="quiet"else 12)
                out={j:sum(z[j]for z in v)for j in v[0]if j not in ("n","k","family","mode")}
                assert out["repair"]-out["spoil"]==out["difference"]==out["correct"]-out["before_ok"]
                summary.append(dict(**tag,family=family,mode=mode,n=len(v),**out))
        for mode in TESTS:
            f,b=(subsets[side]["route",mode]for side in ("original","adapted"))
            assert [v["n"]for v in f]==[v["n"]for v in b]==optical()
            lost=[(x,y)for x,y in zip(f,b,strict=True)if x["before_ok"]and not y["before_ok"]]
            harm=sum(x["spoil"]for x,y in lost)
            rescue=sum(y["repair"]for x,y in lost)
            both=sum(x["spoil"]*y["repair"]for x,y in lost)
            effects.append(dict(seed=i,arm=a,mode=mode,n=len(lost),induced=harm,recovered=rescue,
                           shared=both,signal=int(a=="pupil"and mode=="both"and min(harm,rescue)>=4)))
    return dict(changes=cases,scores=summary,contrast=effects)


def verify():
    table=aggregate(**{k:list(rows(k,"teller"))for k in ("jobs","items")})
    for k,v in table.items():assert list(rows(k,"teller"))==v,k
    for z in table["scores"]:
        if z["mode"]in ("both","relay","advance"):
            print("TELLER",*[z[v]for v in ("seed","arm","side","family","mode","correct","repair","spoil","winner")])
    for z in table["contrast"]:print("TELLER effect",*z.values())


if __name__=="__main__":verify()
