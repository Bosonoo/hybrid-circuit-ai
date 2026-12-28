"""RECAST. Check repeat equality before reducing to anonymous metrics."""
from pathlib import Path
import sys,hashlib,json
sys.path.insert(0,str(Path(__file__).resolve().parent))
import recast_counts as c
from recast_counts import MODES,ARMS,pin
from report import output


def report(h):
    table=dict(runs=[],items=[],coeff=[])
    base=Path(__file__).resolve().parent
    for i in (1,2,3):
        root=h/"v2recast28"/str(i)
        assert root.resolve()==root
        if not (root/"repeat.json").is_file():continue
        paths=[root/(k+".json")for k in ("exam","repeat")]
        assert all(p.resolve()==p for p in paths)
        a,b=(p.read_bytes()for p in paths)
        x,y=json.loads(a),json.loads(b)
        z=x["proof"]
        assert z==y["proof"]and pin(z)==x["stamp"]==y["stamp"]
        cfg=z["cfg"]
        assert cfg["seed"]==i
        for key,name in (("file","recast_run"),("cases","recast_cases"),("phrase","phrasing_cases")):
            assert cfg["code"][key]==hashlib.sha256((base/(name+".py")).read_bytes()).hexdigest()
        gaps=[dict(seed=i,distance=k-6,**{m:cfg["model"][m]["gap"][k]for m in MODES})for k in range(13)]
        assert cfg["source"]["reader"]==cfg["model"]["actual"]["fingerprint"]
        schedule=[(m,p,t)for m in MODES for p in ARMS for t in range(48,96,12)]
        entries=[]
        for (m,p,t),u in zip(schedule,z["episodes"],strict=True):
            assert len(u["records"])==12
            for j,r in enumerate(u["records"],t):
                entries.append(dict(seed=i,mode=m,panel=p,j=j,batch=pin(u),**r))
        table["runs"].append(dict(seed=i,deck=cfg["deck"],reader=cfg["source"]["reader"],
            guide=cfg["source"]["guide"],parameters=pin(cfg["model"]),code=pin(cfg["code"]),
            prior=pin(cfg["source"]),exam=x["stamp"],repeat=hashlib.sha256(b).hexdigest(),
            items=pin(entries),weights=pin(gaps),exam_ms=round(1000*x["seconds"]),repeat_ms=round(1000*y["seconds"])))
        table["items"].extend(entries);table["coeff"].extend(gaps)
    table.update(c.total(table["runs"],table["items"],table["coeff"]))
    for label,data in table.items():
        for n in range(0,len(data),480):output(f"recast_{label}_{n//480+1:03d}.csv",data[n:n+480])
    c.verify()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    report(Path(sys.argv[1]))
