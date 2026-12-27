"""LENGTHWISE. Audit every course and probe, including spoiled outputs and baselines."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import lengthwise_cases as c
from lengthwise_cases import SETS,ARMS,PANELS,EXPECTED,WAYS,STEPS,pin
from byname_counts import contrast
from guestword_counts import single
from loom_counts import rows,buckets

RAW=("fits","steps","runs","timing","items")
CODE="lengthwise"


def recount(table):
    fits=table["fits"]
    traces=buckets(table["steps"],"seed","arm")
    assert len(fits)==len(traces)==6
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
    before=buckets([q for q in rows("items","guestword")if q["method"]=="invite"],"seed","dataset")
    assert len(runs)==len(tests)==len(table["runs"])==9 and len(timed)==45
    assert len({r["program"]for r in table["runs"]})==1
    for i in (1,2,3):
        for a in ARMS:
            r,=runs[i,a]
            assert all(r[k]==previous[i][k]for k in ("base","topic","net","view","model","held","source","version"))
            assert r["guest"]==previous[i]["exam"]and r["latest"]==c.digest()
            if a!="frozen":
                f,=[x for x in fits if x["seed"]==i and x["arm"]==a]
                assert r["active"]==f["learned"]and f["first"]==r["model"]and f["practice"]==r["course"]
            else:assert r["active"]==r["model"]
            items=tests[i,a]
            assert pin(items)==r["items"]and len(items)==3600
            assert all(q["method"]=="invite"for q in items)
            for d in SETS:
                tick,=timed[i,a,d]
                assert tick["n"]==30 and tick["ns"]>0 and tick["again"]>0
                if d in c.guest.SETS and a=="frozen":
                    same=[{k:v for k,v in q.items()if k!="arm"}for q in items if q["dataset"]==d]
                    assert same==before[i,d]


def totals(table):
    recount(table)
    observed=buckets(table["items"],"seed","arm","dataset","panel","j")
    assert len(observed)==10800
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
                for a in ARMS:
                    b=dict(seed=i,arm=a,dataset=d,panel=panel)
                    data=[observed[i,a,d,panel,j]for j in range(48)]
                    assert all([x["t"]for x in v]==[0,1,2]for v in data)
                    for j,trial in enumerate(data):
                        task=c.setup(d,panel,j)
                        first,second,story=trial
                        code=c.alternate.target(task)
                        for ix,v in enumerate(trial):
                            original=observed[i,"frozen",d,panel,j][ix]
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
                for ctrl in ("frozen","close"):
                    yes,no=[points[i,d,panel,a,"settle"]for a in ("across",ctrl)]
                    changes.append(dict(seed=i,dataset=d,panel=panel,control=ctrl,repair=contrast(yes,no),loss=contrast(no,yes)))
            def pick(p="wording",a="across",w="settle"):return signals[i,d,p,a,w]
            v=pick()
            before=pick(a="frozen")
            close=pick(a="close")
            spoil={p:contrast(points[i,d,p,"frozen","settle"],points[i,d,p,"across","settle"])
                    for p in ("ordinary","meaning","distance")}
            bad=pick("unknown")["claim"]
            risk=pick("unknown","frozen")["claim"]
            decisions.append(dict(seed=i,dataset=d,ordinary=pick("ordinary")["all_nine"],
                     meaning=pick("meaning")["all_nine"],distance=pick("distance")["all_nine"],
                     first=v["first"],link=v["written"],short=close["written"],original=before["written"],
                     gain=v["written"]-close["written"],wording=v["all_nine"],control=close["all_nine"],
                     frozen=before["all_nine"],unknown=bad,prior=risk,groups=v["groups"],
                     **{"lost_"+k:w for k,w in spoil.items()},
                     preserve=int(max(spoil.values())<=2 and bad<=risk)))
    gates=[]
    for i in range(1,4):
        first=[v for v in decisions if v["seed"]==i and v["dataset"]in c.guest.SETS]
        near,far=[x for x in decisions if x["seed"]==i and x["dataset"]in ("near","far")]
        gain=sum(v["gain"]for v in first)
        minimum=min(v["wording"]for v in [*first,far])
        direct=gain>=24 and far["gain"]>=12
        safe=all(v["preserve"]for v in [*first,near,far])
        gates.append(dict(seed=i,close=sum(v["short"]for v in first),across=sum(v["link"]for v in first),
                     gain=gain,new=far["gain"],short=near["gain"],minimum=minimum,paths=int(direct),
                     preserve=int(safe),qualified=int(direct and minimum>=24 and safe)))
    return dict(summary=summary,positions=positions,change=changes,decision=decisions,gates=gates)


def verify():
    export=totals({k:list(rows(k,CODE))for k in RAW})
    for k,v in export.items():assert v==list(rows(k,CODE)),k
    for r in export["gates"]:print("LENGTHWISE",r)
    return export


if __name__=="__main__":verify()
