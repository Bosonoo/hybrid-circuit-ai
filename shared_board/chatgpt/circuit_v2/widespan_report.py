"""WIDESPAN. Verified replay, item measurements and conditional decisions only."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from widespan_run import (code,place,read,sha,pin,fit,rows,WINDOW,STAMP,METHODS)
from widespan_counts import total,verify
from report import output


def report(h):
    fit.setup()
    runs=[];items=[]
    for i in (1,2,3):
        d=place(h,i)
        if not (d/"repeat.json").exists():continue
        x,y=[read(d/(p+".json"))for p in ("exam","repeat")]
        z=x["proof"]
        assert z==y["proof"]and pin(z)==x["stamp"]==y["stamp"]
        cfg=z["cfg"].copy()
        assert cfg["seed"]==i and cfg["code"]==code()and cfg["deck"]==STAMP
        cfg["code"]=pin(cfg["code"])
        offsets=cfg.pop("offset")
        assert len(offsets)==2*WINDOW+1
        assert all(t["sham"]==t["normal"]for t in z["batches"])
        data=[dict(seed=i,method=a,**r)for t in z["batches"]for a in METHODS for r in t[a]["items"]]
        runs.append(dict(**cfg,exam=x["stamp"],repeat=sha(d/"repeat.json"),items=pin(data),
            exam_ms=round(1000*x["seconds"]),repeat_ms=round(1000*y["seconds"]),
            **{("past"if x<0 else "ahead")+str(abs(x)):q for x,q in enumerate(offsets,-WINDOW)}))
        items.extend(data)
    table=dict(runs=runs,items=items,**total(runs,items))
    for k,g in table.items():
        for j in range(0,len(g),480):output(f"widespan_{k}_{1+j//480:03d}.csv",g[j:j+480])
        assert g==list(rows(k,"widespan"))
    verify()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    report(Path(sys.argv[1]))
