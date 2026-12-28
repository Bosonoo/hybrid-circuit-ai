"""BILLFOLD. Independent public grading of contact receipts."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from switchplate_counts import buckets,rows,pin,changed,validate,DECK,TRIALS,deck,COLUMNS

ARMS=("base","write","search","both","sham","donor")


def total(runs,items,probes):
    assert DECK==validate()and runs
    by=buckets(items,"seed","panel","arm","deck")
    cases=buckets(items,"seed")
    previous=buckets((r for r in rows("items","switchplate")if r["course"]=="guide"and r["arm"]=="both"),
                     "seed","panel","deck")
    reference=buckets(rows("runs","switchplate"),"seed","course")
    exam=buckets(probes,"seed")
    summary=[];changes=[];diagnostics=[];decision=[]
    for r in runs:
        i=r["seed"]
        old,=reference[i,"guide"]
        assert r["deck"]==DECK and r["source"]==old["source"]and r["model"]==old["checkpoint"]
        assert len(cases[i,])==96*38 and pin(cases[i,])==r["items"]
        assert len(exam[i,])==96 and pin(exam[i,])==r["probes"]
        bundles={}
        maxloss=0;added=0;quiet=0
        for d,offset in (("seen",0),("fresh",48)):
            raw=exam[i,][offset:offset+48]
            assert [e["j"]for e in raw]==list(range(offset,offset+48))
            diagnostics.append(dict(seed=i,deck=d,**{k:sum(v[k]for v in raw)
                        for k in raw[0]if k not in ("seed","j","edge_ppm")},
                        mean_edge_ppm=round(sum(v["edge_ppm"]for v in raw)/48)))
            for p in TRIALS:
                x=by[i,p,"base",d]
                for a,b in zip(x,previous[i,p,d],strict=True):
                    for k in ("cast","request","response","group","flip","goal",*COLUMNS):assert a[k]==b[k],k
                for a in (ARMS if p=="split"else ARMS[:4]):
                    z=by[i,p,a,d]
                    tags=dict(seed=i,panel=p,deck=d,arm=a)
                    assert len(z)==48
                    for j,v in enumerate(z,offset):
                        g,_,f,t,_,cast,_,_,q=deck()[j]
                        assert (v["group"],v["flip"],v["goal"],v["cast"],v["request"])==(g,f,t,pin(cast),pin(q[p]))
                        assert v["correct"]==v["switch"]*v["holder"]*v["place"]
                        assert v["earlier"]==max(v["start"],v["demo"])
                        ok=1-v["opened"]if p=="quiet"else v["correct"]
                        assert v["whole"]==ok*v["later"]*(1-v["earlier"])*(1-v["unexpected"])
                    if a=="sham":
                        for m,n in zip(z,by[i,p,"both",d],strict=True):
                            assert all(m[k]==n[k]for k in m if k!="arm")
                    n=sum(all(v["whole"]for v in z[j:j+4])for j in range(0,48,4))
                    sums={k:sum(v[k]for v in z)for k in (*COLUMNS,"start","demo")}
                    entry=dict(**tags,**sums,quad=n,route=round(sum(v["remote_ppm"]for v in z)/48),
                               local=round(sum(v["local_ppm"]for v in z)/48))
                    bundles[d,p,a]=entry
                    summary.append(entry)
                    for k in ("correct","later","whole"):
                        delta=changed(x,z,k)
                        changes.append(dict(**tags,key=k,**delta))
                        if d=="fresh"and a=="both"and p!="split"and k!="whole":maxloss=max(maxloss,delta["spoils"])
                    if d=="fresh"and p=="quiet"and a=="both":
                        added=changed(x,z,"opened")["repairs"]
                        quiet=sums["opened"]
        held=bundles["fresh","split","both"]
        paired=zip(by[i,"split","both","fresh"],by[i,"split","donor","fresh"],strict=True)
        donor=sum(a["correct"]*b["opposite"]for a,b in paired)
        gap=held["quad"]-max(bundles["fresh","split",v]["quad"]for v in ("write","search"))
        enough=int(held["correct"]>=40 and held["quad"]>=8 and gap>=4 and 4*donor>=3*held["correct"])
        protect=int(maxloss<=2 and added==0)
        decision.append(dict(seed=i,split=held["correct"],groups=held["quad"],gap=gap,donor=donor,
                      worst=maxloss,added=added,withdrawal=quiet,enough=enough,protect=protect,
                      screen=int(enough and protect and quiet==0)))
    return dict(summary=summary,paired=changes,diagnostics=diagnostics,gate=decision)


def verify():
    table=total(*(list(rows(k,"billfold"))for k in ("runs","items","probes")))
    for k,v in table.items():assert list(rows(k,"billfold"))==v,k
    for r in table["gate"]:print("BILLFOLD",r)


if __name__=="__main__":verify()
