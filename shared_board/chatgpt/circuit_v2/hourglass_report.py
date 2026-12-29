"""HOURGLASS. Record distinct evidence and re-use shared rows only after exact replay."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import hourglass_run as trial
import hourglass_counts as census
from pendulum_report import events,public,fit,order,pin,sha,output,setup


def collect(h,i,d):
    cfg,_,models=trial.stamp(h,i)
    check,a,b=[trial.checked(d,cfg,n)for n in ("check","exam","repeat")]
    assert a["proof"]==b["proof"]
    left=a["proof"]
    right=b["proof"]
    links=[trial.compare(h,i,cfg,r["proof"]["queries"],r["proof"]["accounts"],p)
           for r,p in ((check,"check"),(a,"exam"),(b,"repeat"))]
    if links[-1]:
        assert links[0] and links[1]==links[2] and links[2]["trials"]==order.COUNT
        evidence=links[-1]
    else:
        assert i!=1
        evidence=dict(companion="pending",reference="pending",native="pending")
    data,initial=events(h,i,cfg,a,b)
    study=order.cases.audit(i)
    assert pin(study)==fit.STAMP[i-1]==pin(public.materials(i))
    summary=dict(seed=i,pack=cfg["pack"],deck=cfg["deck"],parent=pin(left["queries"]),
              neutral=pin(initial["neutral"]),study=pin(study),code=cfg["code"],receipt=pin(cfg),
              charge=0,check=check["digest"],exam=a["digest"],repeat=b["digest"],
              first=sha(d/"exam.json"),second=sha(d/"repeat.json"),ms=round(a["seconds"]*1.e3),
              again=round(b["seconds"]*1.e3),n=len(left["queries"]),trials=len(data["tests"]),
              same=pin(left["accounts"]),back=pin(right["accounts"]),
              series=pin(left["queries"]),reverse=pin(right["queries"]),
              signals=pin(left["queries"]),origin=evidence["companion"],earlier=evidence["native"],
              match=evidence["reference"],matched=int(bool(links[-1])),reuse=int(i==1),
              **{k:pin(v)for k,v in data.items()})
    if summary["reuse"]:
        for k in census.COLUMNS:
            assert [r for r in census.rows(k,"pendulum")if r["seed"]==i]==data[k]
            data[k]=[]
    return dict(runs=[summary],**data)


def report(h):
    data={k:[]for k in public.RAW}
    for i in (1,2,3):
        d=h/trial.ROOT/str(i)
        assert d.resolve()==d
        if (d/"repeat.json").is_file():
            for k,v in collect(h,i,d).items():data[k].extend(v)
    data.update(census.analyse(data))
    for k,v in data.items():
        step=336 if k=="tests"else 1200
        for j in range(0,len(v),step):
            output(f"hourglass_{k}_{j//step+1:03d}.csv",v[j:j+step])
    census.verify()


if __name__=="__main__":
    setup()
    report(Path(sys.argv[1]))
