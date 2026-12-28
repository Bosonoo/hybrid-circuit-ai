"""TRIMTAB. Publish per-case counters and state signatures, never text or weights."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from trimtab_run import MODES,TRIALS,SCENES,place,read,pin,sha,code,train,fingerprint
from trimtab_counts import total,verify
from report import output
from trimtab_run import study


def report(h):
    train.old.pa.fit.setup()
    fits=[];steps=[]
    table=dict(runs=[],paths=[],switches=[])
    for i in (1,2,3):
        d=place(h,i)
        if not (d/"repeat.json").is_file():continue
        x,y=[read(d/(p+".json"))for p in ("exam","repeat")]
        z=x["proof"]
        assert z==y["proof"]and pin(z)==x["stamp"]==y["stamp"]
        cfg=z["cfg"].copy()
        assert cfg["seed"]==i and cfg["code"]==code()
        cfg["code"]=pin(cfg["code"])
        tags={a:train.load(h,i,a)[0].state_dict()for a in train.ARMS}
        assert fingerprint(tags)==cfg["gates"]
        folder=study.path(h,i,"keep")
        pre,fit=[read(folder/(k+".json"))for k in ("pre","fit")]
        training=fit["cfg"]
        assert training==pre["cfg"]and training["code"]==study.files()
        assert pin(training)==cfg["course"]and pre["log"]==fit["log"][:110]
        assert training["text"]==study.COURSE[i-1]and training["floor"]==cfg["current"]
        assert training["author"]==cfg["source"]and training["rate"]==study.LR and training["scale"]==2.
        examples=study.plan(i)
        for ref,j in ((pre,100),(fit,384)):
            p=study.checkpoint(folder,j,training,ref["mark"])
            assert p["log"]==pin(ref["log"][:j])and fingerprint(p["net"])==ref["log"][j-1]["model"]
        for a,q in zip(examples,fit["log"],strict=True):
            assert q["batch"]==pin(a)
            loss={k:round(q[k]*1.e9)for k in ("loss","direct","idle","drift","grad")}
            steps.append(dict(seed=i,j=q["j"],n=q["n"],batch=q["batch"],**loss,
                 model=q.get("model","none"),opt=q.get("optimizer","none")))
        fits.append(dict(seed=i,cfg=pin(training),parent=cfg["current"],final=fit["log"][-1]["model"],
                  course=training["text"],frozen=training["fixed"],pre=pin(pre["mark"]),finish=pin(fit["mark"]),
                  repeat=fit["replay"],count=training["trained"]-33,tensors=cfg["tensors"],
                  pre_ms=round(pre["seconds"]*1000),fit_ms=round(fit["seconds"]*1000)))
        paths=[];switch=[]
        for (name,depth),bag in zip(TRIALS,z["relations"],strict=True):
            for mode in MODES:
                q=bag[mode]
                assert len(q["records"])==96
                for j,r in enumerate(q["records"]):
                    paths.append(dict(seed=i,part=name,depth=depth,j=j,mode=mode,snapshot=q["snapshot"],**r))
        jobs=[(p,j)for p in SCENES for j in range(48,96,12)]
        for (panel,j),b in zip(jobs,z["data"],strict=True):
            for mode in MODES:
                q=b["cases"][mode]
                assert len(q["examples"])==12
                for index,r in enumerate(q["examples"],j):
                    switch.append(dict(seed=i,panel=panel,j=index,mode=mode,
                        **{k:q[k]for k in ("before","anchor","after","final","state")},**r))
        table["paths"].extend(paths)
        table["switches"].extend(switch)
        table["runs"].append(dict(**cfg,exam=x["stamp"],repeat=sha(d/"repeat.json"),paths=pin(paths),
           switches=pin(switch),exam_ms=round(x["seconds"]*1000),repeat_ms=round(y["seconds"]*1000)))
    table.update(total(**table))
    table.update(steps=steps,fits=fits)
    for k,g in table.items():
        for j in range(0,len(g),480):output(f"trimtab_{k}_{j//480+1:03d}.csv",g[j:j+480])
    verify()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    report(Path(sys.argv[1]))
