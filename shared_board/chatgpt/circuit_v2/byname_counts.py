"""BYNAME. Receipt-bound contact scores. No machine or training weights needed."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import byname_cases as c
from loom_counts import rows,buckets
from byname_cases import PANELS,STEPS_TO_ASK,WAYS,ARMS,CHECK,pin
CODE="byname"
KEYS=("seed","arm")
RAW=("fits","steps","runs","items")
COUNTS=("point","first","written","item","person","place","all_facts","other","familiar")


def course(table):
    training=buckets(table["fits"],*KEYS)
    steps=buckets(table["steps"],*KEYS)
    assert len(training)==len(table["fits"])==6
    assert set(training)==set(steps)=={(i,a)for i in range(1,4)for a in ARMS}
    for i in (1,2,3):
        practice=[c.practice(i,t)for t in range(1,c.STEPS+1)]
        for a in ARMS:
            r,=training[i,a]
            assert r["course"]==pin(practice)and r["scale"]==2*int(a=="keep")
            assert r["trained"]==1650 and r["effective"]==1617 and r["replay"]==10
            seq=steps[i,a]
            assert seq[-1]["model"]==r["model"]!=r["base"]
            assert all(q["j"]==j and q["n"]==16 and q["batch"]==pin(z)
                       for j,(q,z)in enumerate(zip(seq,practice,strict=True),1))
            assert all(min(q["drift"],q["loss"],q["direct"],q["idle"],q["grad"])>=0 for q in seq)
            assert all(abs(q["loss"]-q["direct"]-.25*q["idle"]-r["scale"]*q["drift"])<=4 for q in seq)
            assert all(len(q["model"])==len(q["opt"])==64 for q in seq[99:110])
    return training


def contrast(positive,negative):
    return sum(int(a==1 and b==0)for a,b in zip(positive,negative,strict=True))


def totals(table):
    training=course(table)
    runs=buckets(table["runs"],*KEYS)
    data=buckets(table["items"],*KEYS)
    assert set(data)==set(runs)=={(i,a)for i in range(1,4)for a in CHECK}
    totals=[]
    series=[]
    pairs=[]
    decisions=[]
    contrasts=[]
    for i in (1,2,3):
        proof,=[v for v in rows("writers","playhouse")if v["seed"]==i and v["arm"]=="linked"]
        summaries={}
        visits={}
        for a in CHECK:
            r,=runs[i,a]
            orig,=runs[i,"parent"]
            assert r["deck"]==c.digest()and r["net"]==proof["model"]and r["source"]==proof["fit"]
            assert all(r[k]==orig[k]for k in ("view","fixed","topic","base","source","code"))
            if a=="parent":assert r["base"]==r["model"]
            else:
                fit,=training[i,a]
                assert (fit["model"],fit["fixed"],fit["base"])==(r["model"],r["fixed"],r["base"])
            whole=data[i,a]
            assert len(whole)==2880 and pin([{k:v for k,v in x.items()if k not in KEYS}for x in whole])==r["items"]
            blocks=buckets(whole,"panel","way","j")
            assert len(blocks)==5*4*48
            for k,p in enumerate(PANELS):
                d=c.EXPECTED[k]
                for way in WAYS:
                    h=dict(seed=i,arm=a,panel=p,way=way)
                    strict=[]
                    final=[]
                    headings=[]
                    for j in range(48):
                        q=blocks[p,way,j]
                        tag=pin(c.setup(p,j))
                        assert [z["word"]for z in q]==list(STEPS_TO_ASK)
                        for t,z in enumerate(q):
                            base=blocks[p,"base",j][t]
                            assert z["task"]==tag and all(z[v]==base[v]for v in
                                   ("source","depth","point","site","alignment","written","intent","first","oracle_depth"))
                            assert z["point"]in (0,1)and abs(z["alignment"])<=1000001
                            assert 0<=z["depth"]<=4 and 0<=z["oracle_depth"]<=4 and 0<=z["shift"]<=2
                            outside=blocks[PANELS[c.OFFSET[k]],"base",j][t]["depth"]
                            desired=dict(base=0,once=1,settle=max(0,z["depth"]-2),offset=max(0,outside-2))
                            assert z["shift"]==desired[way]
                            if z["shift"]==0:assert z["spelling"]==base["spelling"]
                            assert z["all_facts"]==z["item"]*z["person"]*z["place"]
                            assert z["all_facts"]+z["other"]<=z["familiar"]<=1
                            if not d:assert not (z["first"]or z["written"]or z["all_facts"])
                        strict.append(int(all(z["all_facts"]for z in q)))
                        final.append(q[2]["all_facts"])
                        headings.append(int(all(z["depth"]==d for z in q)))
                    group=[]
                    for j in range(0,48,4):
                        ok=int(all(strict[j:j+4]))
                        both=sum(strict[j+x]*strict[j+x+2]for x in range(2))
                        pairs.append(dict(**h,j=j//4,both=both,all_four=ok))
                        group.append(ok)
                    for t,step in enumerate(STEPS_TO_ASK):
                        partition=[blocks[p,way,j][t]for j in range(48)]
                        match=sum(z["depth"]==d for z in partition)
                        series.append(dict(**h,question=step,n=48,depth=match,
                               suggested=sum(z["depth"]for z in partition),
                               **{s:sum(z[s]for z in partition)for s in COUNTS}))
                    summary=dict(**h,n=48,all_nine=sum(strict),groups=sum(group),reported=sum(headings),story=sum(final),
                                 unknown=sum(z["familiar"]for z in [blocks[p,way,j][0]for j in range(48)])if not d else 0)
                    summaries[a,way,p]=summary
                    visits[a,way,p]=strict
                    totals.append(summary)
        for a in ARMS:
            def count(h,p="settle"):return summaries[a,p,h]["all_nine"]
            now=count("meaning")
            gap=now-count("meaning","base")
            gain=now-summaries["parent","settle","meaning"]["all_nine"]
            timing=now-count("meaning","offset")
            loss=contrast(visits["parent","base","ordinary"],visits[a,"settle","ordinary"])
            level=summaries[a,"settle","meaning"]["groups"]
            fitted=(now>=32 and level>=6 and count("wording")>=20 and count("distance")>=16
                    and loss<=2 and gap>=12 and gain>=12 and timing>=8)
            conditions=now>=12 and count("ordinary")>=24 and gap>=8
            decisions.append(dict(seed=i,arm=a,ordinary=count("ordinary"),spoiled=loss,meaning=now,groups=level,
                   wording=count("wording"),distance=count("distance"),read=gap,fit=gain,timing=timing,
                   passed=int(fitted),qualifies=int(conditions)))
            for p in PANELS[:-1]:
                z=visits[a,"settle",p]
                for variant,w in (("parent","base"),("parent","settle"),(a,"base"),(a,"once"),(a,"offset")):
                    ref=visits[variant,w,p]
                    contrasts.append(dict(seed=i,arm=a,panel=p,control=variant,method=w,repairs=contrast(z,ref),losses=contrast(ref,z)))
    admit=all(v["qualifies"]for v in decisions if v["arm"]=="keep")
    for q in decisions:q["author"]=int(admit)
    return dict(summary=totals,positions=series,pairs=pairs,decision=decisions,changes=contrasts)


def verify():
    report=totals({k:list(rows(k,CODE))for k in RAW})
    for k,v in report.items():assert v==list(rows(k,CODE)),k
    for q in report["decision"]:print("BYNAME",q)
    return all(v["author"]for v in report["decision"])


if __name__=="__main__":verify()
