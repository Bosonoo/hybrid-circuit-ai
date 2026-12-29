"""Compare PENDULUM public tables to both independent passes and verified restarts."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import pendulum_run as run
import pendulum_counts as public
from pendulum_run import order,fit,setup,lab,pin,sha,read,ARMS,place
from report import output


def events(h,i,cfg,a,b):
    """One shared record format for the same independent observations and course."""
    accounts=a["proof"]["accounts"]
    data={k:[]for k in public.RAW[1:]}
    initial=read(place(h,i)/"prepare.json")
    for note,phase in ((a,"exam"),(b,"repeat")):
        for tag in ("front",*order.ARMS):
            data["cost"].append(dict(seed=i,stage=phase,part=tag,lines=order.COUNT,ns=note["ns"][tag]))
    for key in fit.TRAIN:
        neutral,=[t for t in initial["neutral"]if t["arm"]==key]
        z=place(h,i,key)
        r,p=[read(z/(phase+".json"))for phase in ("fit","pre")]
        assert pin(r)==cfg["net"][key]["record"]
        rows=[]
        for q in r["rows"]:
            v=dict(q)
            model=v.pop("model","none")
            adam=v.pop("optimizer","none")
            rows.append(dict(seed=i,arm=key,**v,weights=model,adam=adam))
        c=r["cfg"]
        assert c["data"]==initial["features"]
        data["steps"].extend(rows)
        data["fits"].append(dict(seed=i,arm=key,parameters=c["n"],initial=c["init"],
                  start=neutral["start"],checked=neutral["n"],max_error_e9=neutral["scaled"],
                  final=cfg["net"][key]["weights"],replay=r["replay"],lr_ppm=round(1.e6*c["rate"]),
                  first=r["marks"]["100"]["file"],half=r["marks"]["512"]["file"],
                  end=r["marks"]["1024"]["file"],record=pin(r),rows=pin(rows),
                  pre_ms=round(1.e3*p["seconds"]),fit_ms=round(1.e3*r["seconds"])))
    for j,case in enumerate(accounts):
        for idx,(request,r) in enumerate(zip(order.schedule(i,j),case["records"],strict=True)):
            kind,panel,n,k,text,y,_,clock=request
            assert r["query"]==pin(text)
            result=dict(seed=i,j=j,idx=idx,kind=kind,panel=panel,n=n,k=k,clock=clock,request=pin(text),goal=y,bank=r["bank"])
            for arm in order.ARMS:
                x=r["responses"][arm]
                assert set(x)==set(public.SIGNALS)
                for field in public.FIELDS:result[arm+"_"+field]=x[field]
            data["tests"].append(result)
    return data,initial


def collect(h,i):
    d=place(h,i)
    cfg,models,_=run.stamp(h,i)
    prior=order.cases.audit(i)
    check,a,b=[lab.sealed(d/(name+".json")) for name in ("check","exam","repeat")]
    assert a["proof"]==b["proof"]and a["proof"]["cfg"]==cfg
    accounts=a["proof"]["accounts"]
    assert [q["j"]for q in accounts]==list(range(24))
    assert check["proof"]==dict(cfg=cfg,accounts=[accounts[j]for j in run.CALIBRATION])
    data,initial=events(h,i,cfg,a,b)
    data["runs"]=[dict(seed=i,pack=cfg["pack"],deck=cfg["deck"],parent=cfg["parent"],neutral=pin(initial["neutral"]),
         study=pin(prior),code=cfg["code"],receipt=pin(cfg),charge=0,check=check["digest"],
         exam=a["digest"],repeat=b["digest"],first=sha(d/"exam.json"),second=sha(d/"repeat.json"),
         ms=round(a["seconds"]*1.e3),again=round(b["seconds"]*1.e3),
         **{k:pin(v)for k,v in data.items()})]
    return data


def report(h):
    data={k:[]for k in public.RAW}
    for i in (1,2,3):
        d=h/fit.ROOT/str(i)
        assert d.resolve()==d
        if (d/"repeat.json").is_file():
            for k,v in collect(h,i).items():data[k].extend(v)
    data.update(public.analyse(data))
    for k,v in data.items():
        step=336 if k=="tests"else 1200
        for j in range(0,len(v),step):
            output(f"pendulum_{k}_{j//step+1:03d}.csv",v[j:j+step])
    public.verify()


if __name__=="__main__":
    setup()
    report(Path(sys.argv[1]))
