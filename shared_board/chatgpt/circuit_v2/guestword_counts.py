"""GUESTWORD. Reconstruct groups from packed anonymous per-question scores."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import guestword_cases as c
from guestword_cases import SETS,PANELS,WAYS,METHODS,STEPS_TO_ASK,pin
from loom_counts import rows,buckets
from byname_counts import contrast

CODE="guestword"
RAW=("runs","timing","items")


def single(code):
    assert 0<=code<32
    tool,person,place,other,known=[(code>>k)&1 for k in range(5)]
    match=tool*person*place
    assert match+other<=known
    return tool,person,place,match,other,known


def totals(table):
    runs={r["seed"]:r for r in table["runs"]}
    assert len(table["runs"])==3 and sorted(runs)==[1,2,3]
    assert len({x["version"]for x in runs.values()})==1
    previous={r["seed"]:r for r in rows("runs","byname")if r["arm"]=="keep"}
    before={(r["seed"],r["panel"],r["way"]):r for r in rows("summary","byname")if r["arm"]=="keep"}
    data=buckets(table["items"],"seed")
    timed=buckets(table["timing"],"seed","dataset","method")
    assert set(data)=={(1,),(2,),(3,)}and len(timed)==45
    summary=[]
    positions=[]
    change=[]
    decisions=[]
    groups=[]
    for i,r in runs.items():
        orig=previous[i]
        assert all(r[k]==orig[k]for k in ("model","net","topic","view","held","base","source"))
        assert r["initial"]==orig["exam"]and r["deck"]==c.digest()
        a=data[i,]
        assert len(a)==10800 and pin([{k:v for k,v in x.items()if k!="seed"}for x in a])==r["items"]
        tests=buckets(a,"dataset","method","panel","j")
        for d in SETS:
            totals={}
            good={}
            for method in METHODS:
                tick,=timed[i,d,method]
                assert tick["n"]==30 and min(tick[z]for z in ("original_ns","revised_ns","ordinary2","revised2"))>0
                for index,p in enumerate(PANELS):
                    depth=c.EXPECTED[index]
                    cases=[tests[d,method,p,j]for j in range(48)]
                    for j,entry in enumerate(cases):
                        assert [q["t"]for q in entry]==[0,1,2]
                        for t,q in enumerate(entry):
                            base=tests[d,"old",p,j][t]
                            assert all(q[k]==base[k]for k in ("first","written","intent","site"))
                            assert -1000001<=q["alignment"]<=1000001 and q["point"]in (0,1)
                            assert 0<=q["depth"]<=4 and 0<=q["focus"]<=52
                            assert all(0<=q[k]<=100000 for k in ("power","old","gap"))
                            peer=tests[d,method,PANELS[c.OFFSET[index]],j][t]
                            if q["depth"]<=2:assert q["settle"]==q["base"]
                            if q["depth"]==3:assert q["settle"]==q["once"]
                            if peer["depth"]<=2:assert q["offset"]==q["base"]
                            if peer["depth"]==3:assert q["offset"]==q["once"]
                            if peer["depth"]==q["depth"]:assert q["offset"]==q["settle"]
                    for way in WAYS:
                        h=dict(seed=i,dataset=d,method=method,panel=p,way=way)
                        content=[[single(q[way])for q in v]for v in cases]
                        if not depth:assert not any(e[3]for q in content for e in q)
                        for t,name in enumerate(STEPS_TO_ASK):
                            z=[v[t]for v in cases]
                            u=[v[t]for v in content]
                            names=("tool","person","place","all_facts","other","known")
                            positions.append(dict(**h,step=name,n=48,depth=sum(q["depth"]==depth for q in z),
                                  point=sum(q["point"]for q in z),written=sum(q["written"]for q in z),
                                  prior=sum(q["old"]>=50000 for q in z),
                                  **{k:sum(v[t2]for v in u)for t2,k in enumerate(names)}))
                        strict=[int(all(x[3]for x in v))for v in content]
                        pairs=[strict[j]*strict[j^2]for j in range(48)if j%4<2]
                        complete=[int(all(strict[j:j+4]))for j in range(0,48,4)]
                        for k,ok in enumerate(complete):
                            groups.append(dict(**h,j=k,passed=ok,correct=sum(strict[k*4:k*4+4]),pairs=sum(pairs[k*2:k*2+2])))
                        values=dict(**h,n=48,all_nine=sum(strict),groups=sum(complete),pairs=sum(pairs),
                            reported=sum(all(q["depth"]==depth for q in v)for v in cases),
                            story=sum(v[2][3]for v in content),unknown=sum(v[0][5]for v in content)if not depth else 0,
                            introduced_prior=sum(q[0]["old"]>=50000 for q in cases),
                            inferred_prior=sum(q[1]["old"]>=50000 for q in cases),
                            plot_prior=sum(q[2]["old"]>=50000 for q in cases))
                        if d=="first"and method=="old":
                            assert all(values[k]==before[i,p,way][k]for k in ("all_nine","groups","reported","story","unknown"))
                        totals[method,p,way]=values
                        good[method,p,way]=strict
                        summary.append(values)
            def score(m,p="meaning",way="settle",key="all_nine"):return totals[m,p,way][key]
            for m in METHODS[1:]:
                for other in METHODS:
                    if m==other:continue
                    for p in PANELS[:-1]:
                        yes,no=(good[v,p,"settle"]for v in (m,other))
                        change.append(dict(seed=i,dataset=d,method=m,against=other,panel=p,
                                  repairs=contrast(yes,no),spoiled=contrast(no,yes)))
                meaning=score(m)
                ordinary=score(m,"ordinary")
                loss=contrast(good["both","ordinary","settle"],good[m,"ordinary","settle"])
                unknown=score(m,"unknown",key="unknown")
                extra=unknown-score("old","unknown",key="unknown")
                delta=meaning-score("both")
                placement=meaning-score("none")
                gap=meaning-score(m,way="base")
                timing=meaning-score(m,way="offset")
                word=score(m,"wording")
                far=score(m,"distance")
                level=score(m,key="groups")
                benefit=meaning>=32 and level>=6 and ordinary>=36 and far>=16 and gap>=8 and timing>=8 and unknown<=2
                replay=meaning>=12 and ordinary>=24 and gap>=8 and extra<=2
                decisions.append(dict(seed=i,dataset=d,method=m,ordinary=ordinary,meaning=meaning,groups=level,
                      wording=word,distance=far,unknown=unknown,delta=delta,placed=placement,settling=gap,
                      timing=timing,unknown_delta=extra,change=unknown-score("both","unknown",key="unknown"),loss=loss,criteria=int(benefit),entry=int(replay)))
    chosen=[q for q in decisions if q["method"]=="invite"]
    other=[q for q in decisions if q["method"]=="none"]
    assert len(chosen)==len(other)==9
    yes=all(q["entry"]for q in chosen)
    simple=all(q["entry"]for q in other)
    fewer=sum(sum(q["change"]for q in chosen if q["seed"]==i)<0 for i in range(1,4))
    passed=all(q["criteria"]and q["change"]<=0 and q["loss"]<=2 and q["wording"]>=20 and
               q["placed"]>2 for q in chosen)and fewer>=2
    use_simple=simple and (not yes or max(q["placed"]for q in chosen)<=2)
    name="none"if use_simple else"invite"if yes else"blocked"
    for q in decisions:q.update(approved=name,author=int(yes or simple),passed=int(passed))
    return dict(summary=summary,positions=positions,groups=groups,change=change,decision=decisions)


def verify():
    result=totals({k:list(rows(k,CODE))for k in RAW})
    for k,v in result.items():assert v==list(rows(k,CODE)),k
    for v in result["decision"]:
        if v["method"]=="invite":print("GUESTWORD",v)
    return result["decision"]


if __name__=="__main__":verify()
