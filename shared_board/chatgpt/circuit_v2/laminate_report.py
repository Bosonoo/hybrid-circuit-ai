"""LAMINATE. Join exact paired results and publish no text or activations."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from laminate_counts import MODES,EXTRA,pin,total,verify
from placard_report import sha,read,output


def report(h):
    table=dict(runs=[],items=[],contacts=[])
    for i in (1,2,3):
        d=h/"v2laminate28"/str(i)
        if not (d/"repeat.json").is_file():continue
        x,y=(read(d/(p+".json"))for p in ("exam","repeat"))
        z=x["proof"];cfg=z["cfg"]
        assert z==y["proof"]and pin(z)==x["stamp"]==y["stamp"]
        assert cfg["seed"]==i and cfg["files"]["run"]==sha(Path(__file__).resolve().with_name("laminate_run.py"))
        jobs=[(p,j)for p in EXTRA for j in range(48,96,12)]
        data=[];contacts=[]
        for (p,j),g in zip(jobs,z["data"],strict=True):
            stamp=pin(g)
            for m in MODES:
                case=g["cases"][m]
                assert len(g["activity"][m])==len(case["examples"])==12
                for k,example in enumerate(case["examples"]):
                    header=dict(seed=i,panel=p,j=j+k,mode=m,receipt=stamp)
                    data.append(dict(**header,**{u:case[u]for u in ("before","anchor","after","final")},**example))
                    for t,v in enumerate(g["activity"][m][k]):
                        contacts.append(dict(**header,edge=t,**v))
        table["items"].extend(data)
        table["contacts"].extend(contacts)
        table["runs"].append(dict(seed=i,model=cfg["model"],source=cfg["source"],deck=cfg["deck"],
            reference=cfg["reference"],code=pin(cfg["files"]),exam=x["stamp"],repeat=sha(d/"repeat.json"),
            exam_ms=round(1000*x["seconds"]),repeat_ms=round(1000*y["seconds"]),items=pin(data),contacts=pin(contacts)))
    table.update(total(**table))
    for key,group in table.items():
        for n in range(0,len(group),480):output(f"laminate_{key}_{n//480+1:03d}.csv",group[n:n+480])
    verify()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    report(Path(sys.argv[1]))
