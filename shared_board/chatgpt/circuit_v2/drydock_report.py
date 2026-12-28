"""DRYDOCK. Publish per-case counters and state signatures, never text or weights."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from drydock_run import MODES,TRIALS,SCENES,place,read,pin,sha,code,train,fingerprint
from drydock_counts import total,verify
from report import output


def report(h):
    train.old.pa.fit.setup()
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
    for k,g in table.items():
        for j in range(0,len(g),480):output(f"drydock_{k}_{j//480+1:03d}.csv",g[j:j+480])
    verify()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    report(Path(sys.argv[1]))
