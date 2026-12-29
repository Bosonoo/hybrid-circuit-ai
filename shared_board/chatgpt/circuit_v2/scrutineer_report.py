"""Reconcile both SCRUTINEER passes against all four of the original checkpoint reads."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import scrutineer_run as run
import scrutineer_counts as score
from scrutineer_run import cases,lab,ARMS,pin,sha,setup,place,order
from report import output


def collect(h,i,d):
    record,_,_,prior=run.source(h,i)
    check,a,b=[lab.sealed(d/(phase+".json"))for phase in ("check","exam","repeat")]
    proof=a["proof"]
    assert proof==b["proof"]and proof["cfg"]==record
    assert check["proof"]==dict(cfg=record,accounts=[proof["accounts"][j]for j in run.CAL])
    trials=[]
    assert len(proof["accounts"])==24
    for j,trial in enumerate(proof["accounts"]):
        assert j==trial["j"]
        original={(int(p=="fresh")*31,k):v for (p,n,k,*_),v in zip(order.schedule(i,j),
                  prior[j]["records"],strict=True)if p in cases.c.PANELS}
        for (m,k,text,y,_),q in zip(cases.block(i,j),trial["records"],strict=True):
            assert (m,k,pin(text))==(q["m"],q["k"],q["request"])
            for z in (0,31):
                if cases.ref(z,k)!=(m,k):continue
                ref=original.pop((z,k))
                assert ref["query"]==q["request"]and trial["bank"]==ref["bank"]
                assert all(ref["responses"][a]==q["out"][a]for a in ARMS)
            item=dict(seed=i,j=j,mask=m,k=k,goal=y,request=pin(text),bank=trial["bank"],full=pin(q))
            for arm in ARMS:
                for key in score.SIGNALS:item[arm+"_"+key]=q["out"][arm][key]
            trials.append(item)
        assert not original
    r=dict(seed=i,source=record["parent"],receipt=pin(record),deck=record["deck"],charge=0,
            check=check["digest"],exam=a["digest"],repeat=b["digest"],first=sha(d/"exam.json"),
            second=sha(d/"repeat.json"),ms=round(a["seconds"]*1000),again=round(b["seconds"]*1000),
            tests=pin(trials))
    return r,trials


def report(h):
    data=dict(runs=[],tests=[])
    for i in range(1,4):
        d=h/"v2scrutineer29"/str(i)
        assert d.resolve()==d
        if not (d/"repeat.json").is_file():continue
        r,t=collect(h,i,d)
        data["runs"].append(r)
        data["tests"].extend(t)
    data.update(score.analyse(**data))
    for k,v in data.items():
        for j in range(0,len(v),768):output(f"scrutineer_{k}_{j//768+1:03d}.csv",v[j:j+768])
    score.verify()


if __name__=="__main__":
    setup()
    report(Path(sys.argv[1]))
