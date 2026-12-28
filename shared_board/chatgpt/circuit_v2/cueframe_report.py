"""CUEFRAME. No public text, weights or owner material."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from cueframe_run import (folder,train,ROOT,sha,read,pin,ready,manifest,MODES,CROSS,code)
from cueframe_counts import rows,AXES,total,verify
from report import output


def export(h,i):
    d=folder(h,i)
    x,y=[read(d/f"{p}.json")for p in ("exam","repeat")]
    z=x["proof"]
    assert y["proof"]==z and x["stamp"]==y["stamp"]==pin(z)
    cfg=z["cfg"]
    prior=ready(h,i)
    assert cfg["seed"]==i and cfg["parent"]==pin(prior)and cfg["code"]==code()
    assert cfg["models"]==pin(prior["cfg"]["model"])
    tasks=manifest(i)
    assert cfg["deck"]==pin(tasks)
    records=[]
    for g in CROSS:
        for item,pack in zip(tasks[g],z["data"][g],strict=True):
            assert len(pack)==4 and all(len(q)==len(MODES)for q in pack)
            for n,a in enumerate(MODES):
                block=dict(seed=i,scenario=g,arm=a,**item)
                for tag,v in zip(AXES,pack,strict=True):
                    block.update({tag+"_"+name:value for name,value in zip(("decision","gap","lead"),v[n],strict=True)})
                records.append(block)
    return dict(seed=i,deck=cfg["deck"],source=cfg["parent"],nets=cfg["models"],code=pin(code()),
                 engine=cfg["engine"],practice=z["start"],anchor=z["anchor"],
                 exam=x["stamp"],repeat=sha(d/"repeat.json"),records=pin(records),
                 ms=round(1000*x["seconds"]),again=round(1000*y["seconds"])),records


def report(h):
    train.setup()
    runs=[];cells=[]
    for i in (1,2,3):
        if not (h/ROOT/str(i)/"repeat.json").exists():continue
        r,q=export(h,i)
        runs.append(r)
        cells.extend(q)
    assert runs
    tables=dict(runs=runs,cells=cells,**total(runs,cells))
    for k,v in tables.items():
        for j in range(0,len(v),2048):
            output(f"cueframe_{k}_{j//2048+1:03d}.csv",v[j:j+2048])
        assert list(rows(k,"cueframe"))==v,k
    verify()


if __name__=="__main__":report(Path(sys.argv[1]))
