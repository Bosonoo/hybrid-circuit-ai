"""PLACARDR. Bind the two complete orders to the hashes of the PLACARD parent."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from placardr_counts import MODES,PANELS,pin,total,verify
from placard_report import sha,read,output


def report(h):
    table=dict(runs=[],items=[])
    base=Path(__file__).resolve().parent
    for i in (1,2,3):
        d=h/"v2placardr28"/str(i)
        if not (d/"repeat.json").is_file():continue
        x,y=(read(d/(p+".json"))for p in ("exam","repeat"))
        z=x["proof"];cfg=z["cfg"]
        assert z==y["proof"]and x["stamp"]==y["stamp"]==pin(z)
        assert cfg["i"]==i and cfg["files"]==[sha(base/f"placardr_{k}.py")for k in ("run","cell","cases")]
        jobs=[(p,j)for p in PANELS for j in range(48,96,12)]
        data=[]
        for (p,j),g in zip(jobs,z["cases"],strict=True):
            shared={k:g[k]for k in ("before","anchor","after","final")}
            stamp=pin(g)
            for m in MODES:
                v=g["arms"][m]
                assert len(v)==12
                for n,u in enumerate(v,j):
                    data.append(dict(seed=i,panel=p,j=n,mode=m,receipt=stamp,**shared,**u))
        table["items"].extend(data)
        table["runs"].append(dict(seed=i,model=cfg["model"],parent=cfg["parent"],deck=cfg["deck"],
            reference=cfg["reference"],code=pin(cfg["files"]),exam=x["stamp"],repeat=sha(d/"repeat.json"),
            exam_ms=round(1000*x["seconds"]),repeat_ms=round(1000*y["seconds"]),items=pin(data)))
    table.update(total(**table))
    for key,group in table.items():
        for n in range(0,len(group),480):output(f"placardr_{key}_{n//480+1:03d}.csv",group[n:n+480])
    verify()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    report(Path(sys.argv[1]))
