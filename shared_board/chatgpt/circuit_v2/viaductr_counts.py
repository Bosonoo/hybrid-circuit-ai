"""VIADUCTR. Recount the paired histories and earlier owner retention from anonymous masks."""
from pathlib import Path
import sys,itertools
sys.path.insert(0,str(Path(__file__).resolve().parent))
from viaduct_counts import measures,rows,buckets
import viaductr_cases as c
from viaductr_cases import pin
MAIN="viaductr"
DECK="48aa7e12641c9c255a717765900e38540977460bd52bae39a5245cbd870a1f2d"
RAW=("fits","curve","runs","items","earlier")


def compare(a,b):
    return (sum(x<y for x,y in zip(a,b,strict=True)),sum(x>y for x,y in zip(a,b,strict=True)))


def count(doc):
    assert c.digest()==DECK
    fits=buckets(doc["fits"],"seed","arm")
    steps=buckets(doc["curve"],"seed","arm")
    key=("seed","arm","depth","panel")
    headers=buckets(doc["runs"],*key)
    log=buckets(doc["items"],*key)
    old=buckets(doc["earlier"],"seed","arm")
    assert set(headers)==set(log)==set(itertools.product(range(1,4),c.CHECK,c.DEPTHS,c.PANEL))
    assert set(fits)==set(steps)==set(itertools.product(range(1,4),c.ARMS))
    assert set(old)==set(itertools.product(range(1,4),c.CHECK))
    baseline={(p["seed"],p["depth"],p["style"]):p for p in rows("runs","viaduct")
              if p["deposit"]=="settle"and p["header"]=="sharp"and p["style"]!="ideal"}
    tables=[]
    prior=[]
    combined=[]
    gains=[]
    kept={}
    eligible={}
    for i in (1,2,3):
        for a in c.ARMS:
            fit,=fits[i,a]
            r=steps[i,a]
            assert len(r)==c.STEPS and all(row["j"]==j for j,row in enumerate(r,1))
            assert r[-1]["model"]==fit["final"]and fit["deck"]==DECK and fit["replay"]==10
            assert [u["batch"]for u in r]==[u["batch"]for u in steps[i,"direct"]]
            assert r[0]["model"]==steps[i,"direct"][0]["model"]
        for a in c.CHECK:
            v=old[i,a]
            assert len(v)==96 and [r["j"]for r in v]==list(range(96))
            assert all(r["ok"]==r["h1"]*r["h2"]*r["p1"]*r["p2"]for r in v)
            gain,loss=compare([q["ok"]for q in old[i,"before"]],[q["ok"]for q in v])
            kept[i,a]=loss
            prior.append(dict(seed=i,arm=a,n=96,repair=gain,spoil=loss,
                     **{k:sum(q[k]for q in v)for k in ("h1","h2","p1","p2","ok")}))
            result={}
            for d,p in itertools.product(c.DEPTHS,c.PANEL):
                fit,=headers[i,a,d,p]
                group=log[i,a,d,p]
                assert fit["deck"]==DECK and pin(group)==fit["records"]and fit["older"]==pin(v)
                assert [u["j"]for u in group]==list(range(c.N))
                if a=="before"and p in ("at","in"):
                    check=baseline[i,d,p]
                    assert fit["proof"]==check["proof"]and fit["writer"]==check["writer"]
                if a!="before":assert fit["model"]==fits[i,a][0]["final"]
                score,out=measures(group)
                _,pre=measures(log[i,"before",d,p])
                best,miss=compare(pre,out)
                score.pop("alias")
                score.pop("ordinary")
                tags=dict(seed=i,arm=a,depth=d,panel=p)
                result[d,p]=dict(**tags,**score,repaired=best,spoiled=miss,net=best-miss)
                tables.append(result[d,p])
                if d==4:eligible[i,a,p]=score["blind"]
            passed=all(w["blind"]>=36 and(d<3 or w["blind"]-w["two"]>=12)
                   for (d,p),w in result.items()if p in ("in","at")and d<=4)
            crossed=all(w["blind"]>=(36 if p=="fresh"else 24)
                   for (d,p),w in result.items()if p in ("fresh","sits")and d<=4)
            combined.append(dict(seed=i,arm=a,main=int(passed),transfer=int(crossed),
                retained=int(loss<=2),passed=int(passed and crossed and loss<=2)))
        delta=kept[i,"direct"]-kept[i,"keep"]
        worst=min(eligible[i,"keep",p]-eligible[i,"direct",p]for p in c.PANEL)
        gains.append(dict(seed=i,saved=delta,minimum=worst,advantage=int(delta>=3 and worst>=-2)))
    return dict(summary=tables,retention=prior,decision=combined,contrast=gains)


def verify():
    result=count({k:list(rows(k,MAIN))for k in RAW})
    for k,v in result.items():assert v==list(rows(k,MAIN))
    print("VIADUCTR",len(result["summary"]),"panels")
    for r in result["decision"]:print(r)


if __name__=="__main__":verify()
