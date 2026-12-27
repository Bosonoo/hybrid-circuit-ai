"""PINSTRIPE. Audit every course and probe, including spoiled outputs and baselines."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import pinstripe_cases as c
from pinstripe_cases import SETS,ARMS,PANELS,EXPECTED,WAYS,STEPS,pin
from byname_counts import contrast
from guestword_counts import single
from loom_counts import rows,buckets

RAW=("fits","steps","runs","timing","items")
CODE="pinstripe"


def recount(table):
    fits=table["fits"]
    traces=buckets(table["steps"],"seed","arm")
    assert len(fits)==len(traces)==3
    for f in fits:
        i,a=f["seed"],f["arm"]
        v=traces[i,a]
        assert [r["j"]for r in v]==list(range(1,STEPS+1))and [r["model"]for r in v][-1]==f["learned"]
        assert f["total"]==1650 and f["replay"]==10 and f["trace"]==pin(v)
        assert len(v)==STEPS==384 and all(q["n"]==16 and q["grad"]>0 for q in v)
        assert (f["live"],f["padded"])==c.exposure(i)
        assert pin([c.practice(i,j)[c.FIT.index(a)]for j in range(1,STEPS+1)])==f["practice"]
        assert [q["batch"]for q in v]==[pin(c.practice(i,j)[c.FIT.index(a)])for j in range(1,STEPS+1)]
    runs=buckets(table["runs"],"seed","arm")
    tests=buckets(table["items"],"seed","arm")
    timed=buckets(table["timing"],"seed","arm","dataset")
    previous={q["seed"]:q for q in rows("runs","guestword")}
    source=buckets(list(rows("runs","lengthwise")),"seed","arm")
    vary=buckets(list(rows("runs","nameplate")),"seed","arm")
    before=buckets([q for q in rows("items","nameplate")if q["arm"]=="vary"],"seed","dataset")
    assert len(runs)==len(tests)==len(table["runs"])==15 and len(timed)==75
    assert len({r["program"]for r in table["runs"]})==1
    for i in (1,2,3):
        for a in ARMS:
            r,=runs[i,a]
            assert all(r[k]==previous[i][k]for k in ("base","topic","net","view","model","held","source","version"))
            assert r["guest"]==previous[i]["exam"]and r["latest"]==c.digest()
            part=a.split("_")[0]
            if part=="blend":
                f,=[x for x in fits if x["seed"]==i]
                assert r["active"]==f["learned"]and f["first"]==r["model"]and f["practice"]==r["course"]
                assert f["path"]==r["final"]
            else:
                prior,=source[i,"frozen"if part=="original"else part]
                assert all(r[k]==prior[k]for k in ("active","course","final","fit"))
            if a.endswith("_vary"):
                v,=vary[i,"vary"]
                assert (r["controller"],r["source_gate"],r["gate_fit"])==(v["controller"],v["exam"],v["fit"])
            else:assert r["controller"]==r["topic"]and r["source_gate"]==r["gate_fit"]=="frozen"
            items=tests[i,a]
            assert pin(items)==r["items"]and len(items)==3600
            assert all(q["method"]=="invite"for q in items)
            for d in SETS:
                tick,=timed[i,a,d]
                assert tick["n"]==30 and tick["ns"]>0 and tick["again"]>0
                if d in c.guest.SETS and a=="original_vary":
                    assert [dict(q,arm="vary")for q in items if q["dataset"]==d]==before[i,d]


def totals(table):
    recount(table)
    old=list(rows("items","lengthwise"))
    for q in rows("runs","lengthwise"):
        assert pin([v for v in old if (v["seed"],v["arm"])==(q["seed"],q["arm"])])==q["items"]
    observed=buckets([*table["items"],*old],"seed","arm","dataset","panel","j")
    assert len(observed)==28800
    points={}
    signals={}
    summary=[]
    changes=[]
    cases=[]
    decisions=[]
    positions=[]
    for i in range(1,4):
        for d in SETS:
            for panel,depth in zip(PANELS,EXPECTED,strict=True):
                for a in (*c.previous.ARMS,*ARMS):
                    b=dict(seed=i,arm=a,dataset=d,panel=panel)
                    data=[observed[i,a,d,panel,j]for j in range(48)]
                    assert all([x["t"]for x in v]==[0,1,2]for v in data)
                    for j,trial in enumerate(data):
                        task=c.setup(d,panel,j)
                        first,second,story=trial
                        code=c.alternate.target(task)
                        for ix,v in enumerate(trial):
                            ctrl="original_vary"if a.endswith("_vary")else "frozen"
                            match=a.split("_")[0]
                            other=observed[i,"frozen"if match=="original"else match,d,panel,j][ix]
                            assert all(v[k]==other[k]for k in ("written","first"))
                            original=observed[i,ctrl,d,panel,j][ix]
                            assert v["site"]==original["site"]and v["intent"]==original["intent"]
                            assert 0<=v["depth"]<=4 and 0<=v["old"]<=100000
                            if v["depth"]<=2:assert v["settle"]==v["base"]
                            if v["depth"]==3:assert v["settle"]==v["once"]
                        for way in WAYS:
                            records=[single(v[way])for v in trial]
                            complete=int(all(v[3]for v in records))
                            other=int(records[0][5]and not depth)
                            assert depth or not complete
                            cases.append(dict(**b,j=j,way=way,task=pin(task),all_nine=complete,
                               direct=int(first["site"]==code),back=int(second["site"]==0),
                               correct=int(first["intent"]==3 and second["intent"]==4),
                               selected=int(first["focus"]==code),prior=int(second["focus"]==0),
                               old=int(first["focus"]==0),written=first["written"],first=first["first"],
                               claim=other,holder=records[0][1],location=records[1][2]))
                    for way in WAYS:
                        lot=[q for q in cases[-192:]if q["way"]==way]
                        assert len(lot)==48 and [x["j"]for x in lot]==list(range(48))
                        nine=[x["all_nine"]for x in lot]
                        tag=i,d,panel,a,way
                        totals={k:sum(x[k]for x in lot)for k in ("direct","back","correct","selected","prior","old",
                                    "first","written","claim","holder","location","all_nine")}
                        item=dict(**b,way=way,**totals,n=48,groups=sum(all(nine[j:j+4])for j in range(0,48,4)),
                            paired=sum(nine[j]*nine[j^2]for j in range(48)if j%4<2))
                        signals[tag]=item
                        points[tag]=nine
                        summary.append(item)
                        for j in range(3):
                            subset=[v[j]for v in data]
                            vals=[single(v[way])for v in subset]
                            positions.append(dict(**b,way=way,t=j,n=48,
                                 **{k:sum(v[m]for v in vals)for m,k in enumerate(("tool","person","place","all","rival","known"))},
                                 site0=sum(v["site"]==0 for v in subset),focus0=sum(v["focus"]==0 for v in subset),
                                 aligned=sum(v["point"]for v in subset),written=sum(v["written"]for v in subset)))
                for ctrl in ("frozen","close","across","original_vary","close_vary","across_vary","blend"):
                    yes,no=[points[i,d,panel,a,"settle"]for a in ("blend_vary",ctrl)]
                    changes.append(dict(seed=i,dataset=d,panel=panel,control=ctrl,repair=contrast(yes,no),loss=contrast(no,yes)))
            def pick(p="wording",a="blend_vary",w="settle"):
                return signals[i,d,p,a,w]
            def n(p="wording",a="blend_vary",w="settle"):
                return pick(p,a,w)["all_nine"]
            spoil={p:contrast(points[i,d,p,"original_vary","settle"],points[i,d,p,"blend_vary","settle"])
                        for p in ("ordinary","meaning","distance")}
            new,oldrisk=[[x[0]["settle"]for x in [observed[i,a,d,"unknown",j]for j in range(48)]]
                       for a in ("blend_vary","original_vary")]
            regret=contrast([single(x)[5]for x in new],[single(x)[5]for x in oldrisk])
            unknown=pick("unknown")["claim"]
            prior=pick("unknown","original_vary")["claim"]
            assert unknown<=prior+regret
            m=n("meaning")
            gain=m-n("meaning",w="base")
            o=n("ordinary")
            holding=pick()["written"]
            original=pick(a="original_vary")["written"]
            decisions.append(dict(seed=i,dataset=d,ordinary=o,meaning=m,distance=n("distance"),
                 first=pick()["first"],written=holding,original=original,close=pick(a="close")["written"],
                 across=pick(a="across")["written"],base=n(a="original_vary"),near=n(a="close_vary"),
                 far=n(a="across_vary"),simple=n(a="blend"),wording=n(),groups=pick()["groups"],
                 gain=gain,unknown=unknown,prior=prior,fresh_claims=regret,
                 **{"lost_"+k:v for k,v in spoil.items()},
                 preserve=int(max(spoil.values())<=2 and regret==0 and unknown<=2),
                 entry=int(o>=24 and m>=12 and gain>=8 and unknown<=2 and (d in c.guest.SETS or n()>=16))))
    gates=[]
    for i in (1,2,3):
        allrows=[v for v in decisions if v["seed"]==i]
        early,late=allrows[:3],allrows[3:]
        assert len(allrows)==5 and [r["dataset"]for r in late]==["near","far"]
        def both(k):return sum(r[k]for r in late)
        stored=both("written")-max(both("close"),both("across"))
        net=both("wording")-max(both("near"),both("far"))
        keep=min(r["written"]-r["original"]for r in early)
        retained=min(r["wording"]-r["base"]for r in early)
        store=stored>=24 and min(r["written"]for r in late)>=32 and keep>=-2
        together=net>=12 and min(r["wording"]for r in late)>=24 and min(r["wording"]for r in early)>=20
        safe=all(r["preserve"]for r in allrows)
        gates.append(dict(seed=i,written=both("written"),stored=stored,keep=keep,retained=retained,
                 wording=both("wording"),net=net,safe=int(safe),storage=int(store),combined=int(together),
                 entry=int(all(r["entry"]for r in allrows)),qualified=int(store and together and safe and retained>=-2)))
    previous=[x for x in summary if x["arm"]in c.previous.ARMS]
    assert previous==list(rows("summary","lengthwise"))
    return dict(summary=summary,positions=positions,change=changes,decision=decisions,gates=gates)


def verify():
    export=totals({k:list(rows(k,CODE))for k in RAW})
    for k,v in export.items():assert v==list(rows(k,CODE)),k
    for r in export["gates"]:print("PINSTRIPE",r)
    return export


if __name__=="__main__":verify()
