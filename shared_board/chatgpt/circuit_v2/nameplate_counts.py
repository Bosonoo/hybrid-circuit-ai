"""NAMEPLATE. Audit every course and probe, including spoiled outputs and baselines."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import nameplate_cases as c
from nameplate_cases import SETS,ARMS,PANELS,EXPECTED,WAYS,STEPS,pin
from byname_counts import contrast
from guestword_counts import single
from loom_counts import rows,buckets

RAW=("fits","steps","runs","timing","items")
CODE="nameplate"


def recount(table):
    fits=table["fits"]
    traces=buckets(table["steps"],"i","arm")
    assert len(fits)==len(traces)==6
    for f in fits:
        i,a=f["seed"],f["arm"]
        v=traces[i,a]
        assert [r["j"]for r in v]==list(range(1,257))and [r["model"]for r in v][-1]==f["learned"]
        assert sorted(r["index"]for r in v)==list(range(256))
        assert f["total"]==25239 and f["replay"]==10 and f["trace"]==pin(v)
        assert all(q["active"]==20 and 0<=q["addresses"]<=20 and 0<=q["ok"]<=32 for q in v)
        assert pin([r["index"]for r in v])==f["order"]
        same=traces[i,"repeat"]
        assert all(all(x[k]==y[k]for k in ("index","active","seen","padded"))for x,y in zip(v,same,strict=True))
    runs=buckets(table["runs"],"seed","arm")
    tests=buckets(table["items"],"seed","arm")
    timed=buckets(table["timing"],"seed","arm","dataset")
    previous={q["seed"]:q for q in rows("runs","guestword")}
    before=buckets([q for q in rows("items","guestword")if q["method"]=="invite"],"seed","dataset")
    assert len(runs)==len(tests)==len(table["runs"])==9 and len(timed)==36
    assert len({r["program"]for r in table["runs"]})==1
    for i in (1,2,3):
        for a in ARMS:
            r,=runs[i,a]
            assert all(r[k]==previous[i][k]for k in ("base","topic","net","view","model","held","source","version"))
            assert r["guest"]==previous[i]["exam"]and r["latest"]==c.digest()
            if a!="frozen":
                f,=[x for x in fits if x["seed"]==i and x["arm"]==a]
                assert r["controller"]==f["learned"]and f["first"]==r["topic"]and f["practice"]==r["course"]
            else:assert r["controller"]==r["topic"]
            items=tests[i,a]
            assert pin(items)==r["items"]and len(items)==2880
            assert all(q["method"]=="invite"for q in items)
            for d in SETS:
                tick,=timed[i,a,d]
                assert tick["n"]==30 and tick["ns"]>0 and tick["again"]>0
                if d!="again"and a=="frozen":
                    same=[{k:v for k,v in q.items()if k!="arm"}for q in items if q["dataset"]==d]
                    assert same==before[i,d]


def totals(table):
    recount(table)
    observed=buckets(table["items"],"seed","arm","dataset","panel","j")
    assert len(observed)==8640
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
                        code=c.target(task)
                        for ix,v in enumerate(trial):
                            original=observed[i,"frozen",d,panel,j][ix]
                            assert v["written"]==original["written"]and v["first"]==original["first"]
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
                               old=int(first["focus"]==0),written=first["written"],
                               claim=other,holder=records[0][1],location=records[1][2]))
                    for way in WAYS:
                        lot=[q for q in cases[-192:]if q["way"]==way]
                        assert len(lot)==48 and [x["j"]for x in lot]==list(range(48))
                        nine=[x["all_nine"]for x in lot]
                        tag=i,d,panel,a,way
                        totals={k:sum(x[k]for x in lot)for k in ("direct","back","correct","selected","prior","old",
                                    "written","claim","holder","location","all_nine")}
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
                for ctrl in ("frozen","repeat"):
                    yes,no=[points[i,d,panel,a,"settle"]for a in ("vary",ctrl)]
                    changes.append(dict(seed=i,dataset=d,panel=panel,control=ctrl,repair=contrast(yes,no),loss=contrast(no,yes)))
            def pick(p="meaning",a="vary",w="settle"):return signals[i,d,p,a,w]
            v=pick()
            m=v["all_nine"]
            o=pick("ordinary")["all_nine"]
            diff=m-pick(w="base")["all_nine"]
            bad=pick("unknown")["claim"]
            n=pick("wording")["all_nine"]
            u=pick("distance")["all_nine"]
            before=points[i,d,"ordinary","frozen","settle"]
            spoil=contrast(before,points[i,d,"ordinary","vary","settle"])
            entry=int(m>=12 and o>=24 and diff>=8 and bad<=2)
            sufficient=m>=32 and v["groups"]>=6 and n>=20 and u>=16 and spoil<=2 and bad<=2*(d!="again")
            decisions.append(dict(seed=i,dataset=d,ordinary=o,loss=spoil,meaning=m,groups=v["groups"],wording=n,
                     distance=u,unknown=bad,untrained=pick("unknown","frozen")["claim"],replay=pick("unknown","repeat")["claim"],
                     gap=diff,site=v["direct"],control=pick(a="repeat")["direct"],back=v["back"],
                     entry=entry,passes=int(sufficient)))
    author=all(v["entry"]for v in decisions)
    gates=[]
    for i in range(1,4):
        first=[v for v in decisions if v["seed"]==i and v["dataset"]!="again"]
        extra,=[v for v in decisions if v["seed"]==i and v["dataset"]=="again"]
        direct,ctrl,back=[sum(v[k]for v in first)for k in ("site","control","back")]
        gain=direct-ctrl
        useful=direct>=120 and gain>=24 and back>=132 and min(extra["site"],extra["back"])>=32
        ok=all(v["passes"]for v in [*first,extra])
        gates.append(dict(seed=i,repeat=ctrl,vary=direct,gain=gain,back=back,fresh=extra["site"],implicit=extra["back"],
                 improved=int(useful),author=int(author),qualified=int(useful and ok and author)))
    return dict(summary=summary,positions=positions,change=changes,decision=decisions,gates=gates)


def verify():
    export=totals({k:list(rows(k,CODE))for k in RAW})
    for k,v in export.items():assert v==list(rows(k,CODE)),k
    for r in export["gates"]:print("NAMEPLATE",r)
    return export


if __name__=="__main__":verify()
