"""INSCRIPTION. Join exact paired results and publish no text or activations."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from inscription_counts import MODES,PANELS,pin,total,verify
from placard_report import sha,read,output


def report(h):
    table=dict(runs=[],items=[],contacts=[])
    for i in (1,2,3):
        d=h/"v2inscription28"/str(i)
        if not (d/"repeat.json").is_file():continue
        x,y=(read(d/(p+".json"))for p in ("exam","repeat"))
        z=x["proof"];cfg=z["cfg"]
        assert z==y["proof"]and pin(z)==x["stamp"]==y["stamp"]
        assert cfg["seed"]==i and cfg["files"]["run"]==sha(Path(__file__).resolve().with_name("inscription_run.py"))
        jobs=[(p,j)for p in PANELS for j in range(48,96,12)]
        data=[];contacts=[]
        for (p,j),g in zip(jobs,z["data"],strict=True):
            stamp=pin(g)
            assert len(g["signals"])==12
            for n,u in enumerate(g["signals"],j):
                contacts.append(dict(seed=i,panel=p,j=n,receipt=stamp,before=g["before"],anchor=g["anchor"],**u))
            for m in MODES:
                entry=g["history"][m]
                assert len(entry["values"])==12
                for n,u in enumerate(entry["values"],j):
                    data.append(dict(seed=i,panel=p,j=n,mode=m,receipt=stamp,anchor=entry["anchor"],
                        after=entry["after"],final=entry["final"],**u))
        table["items"].extend(data)
        table["contacts"].extend(contacts)
        table["runs"].append(dict(seed=i,model=cfg["model"],source=cfg["source"],deck=cfg["deck"],
            reference=cfg["reference"],code=pin(cfg["files"]),exam=x["stamp"],repeat=sha(d/"repeat.json"),
            exam_ms=round(1000*x["seconds"]),repeat_ms=round(1000*y["seconds"]),items=pin(data),contacts=pin(contacts)))
    table.update(total(**table))
    for key,group in table.items():
        for n in range(0,len(group),480):output(f"inscription_{key}_{n//480+1:03d}.csv",group[n:n+480])
    verify()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    report(Path(sys.argv[1]))
