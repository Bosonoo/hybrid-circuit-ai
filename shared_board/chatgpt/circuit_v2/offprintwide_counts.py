"""OFFPRINTWIDE. Reproduce wording, earlier-deck and exchange results from public measurements."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from headline_cases import FORMS,MODES,ARMS,pin
from offprint_cases import crossing as deck
from loom_counts import rows,buckets


def total(runs,items):
    fitted=buckets(rows("fits","offprint"),"seed","arm")
    sources=buckets(runs,"seed","arm")
    data=buckets(items,"seed","arm")
    originals=buckets([q for q in rows("items","offprint")if q["panel"]=="lines"],"seed","arm","j","part")
    assert len(fitted)==len(runs)==len(data)==len(sources)==12 and len({s["code"]for s in runs})==1
    assert sorted(sources)==sorted((i,a)for i in (1,2,3)for a in ARMS)
    totals=[]
    checks=[]
    for (i,a),family in data.items():
        r,=sources[i,a]
        f,=fitted[i,a]
        assert r["source"]==pin(f)and r["deck"]==pin(deck())and r["items"]==pin(family)
        assert r["gap"]<=200000 and len(family)==768
        known=0
        for q,v in zip(deck(),family,strict=True):
            assert v["case"]==pin(q)and all(v[k]==q[k]for k in ("form","j","part","source"))
            for k in MODES:
                assert v[k+"_hit"]==int(v[k+"_top"]in q["sites"]and v[k+"_majority"])
                assert v[k+"_mass"]==50000000 or v[k+"_majority"]==int(v[k+"_mass"]>50000000)
                assert 0<=v[k+"_mass"]+v[k+"_wrong"]<=100000050
            m=MODES[1+v["form"]]
            assert all(v[m+"_"+w]==v["own_"+w]for w in ("hit","top","majority","mass","wrong"))
            if q["form"]==q["source"]:
                previous,=originals[i,a,q["j"],q["part"]]
                assert all(v["own_"+k]==previous[k]for k in ("top","majority","hit"))
                assert all(abs(v["own_"+k]-previous[k])<=2000 for k in ("mass","wrong"))
                known+=1
        assert known==192
        result={}
        for dest in FORMS:
            samples=[v for v in family if v["form"]==dest]
            groups=list(buckets(samples,"j").values())
            assert len(groups)==48 and all([v["part"]for v in t]==list(range(4))for t in groups)
            for mode in MODES:
                hit,top=mode+"_hit",mode+"_top"
                current=[all(v[hit]for v in t)for t in groups]
                result[dest,mode]=current
                base=result[dest,"own"]
                rise=sum(not x and y for x,y in zip(base,current))
                fall=sum(x and not y for x,y in zip(base,current))
                def both(t,n):return int(t[n][hit]and t[n+1][hit])
                # Site numbering shifts with request length. Compare the identity
                # of the chosen sentence, not its bare word index.
                def sentence(v):
                    q=deck()[16*v["j"]+4*v["form"]+v["part"]]
                    required=v["part"]%2 if v["part"]>=2 else 1-v["part"]%2
                    return required if v[top]in q["sites"]else 1-required if v[top]in q["rival"]else 2
                twins=[(sentence(t[k]),sentence(t[k+2]))for t in groups for k in (0,1)]
                totals.append(dict(seed=i,arm=a,receiver=dest,mode=mode,complete=sum(current),
                    plain=sum(both(t,0)for t in groups),quoted=sum(both(t,2)for t in groups),
                    exact=sum(q[hit]for q in samples),null=sum(q[top]==0 for q in samples),
                    neither=sum(not any(v[hit]for v in t)for t in groups),
                    same=sum(x==y!=2 for x,y in twins),failed=sum(2 in p for p in twins),
                    flip=sum(x!=y and 2 not in (x,y)for x,y in twins),gain=rise,loss=fall))
        n=lambda j,k:sum(result[j,k])
        rest=(0,2,3)
        high=n(1,"own")
        gap=high-max(n(j,"own")for j in rest)
        gain=min(n(j,"one")-n(j,"own")for j in rest)
        loss=min(high-n(1,MODES[1+j])for j in rest)
        sign=min(n(j,"one")-n(j,"reverse")for j in rest)
        checks.append(dict(seed=i,arm=a,**{"rule"+str(j):n(j,"own")for j in FORMS},
              perfect=sum(all(t)for t in zip(*(result[j,"own"]for j in FORMS))),
              gap=gap,gain=gain,loss=loss,sign=sign,preference=int(gap>=12),
              transfer=int(gap>=12 and min(gain,loss)>=8 and sign>=12)))
    return dict(summary=totals,gates=checks)


def verify():
    results=total(*(list(rows(k,"offprintwide"))for k in ("runs","items")))
    for k,v in results.items():assert v==list(rows(k,"offprintwide")),k
    for v in results["gates"]:print("OFFPRINTWIDE",*v.values())
    return results


if __name__=="__main__":verify()
