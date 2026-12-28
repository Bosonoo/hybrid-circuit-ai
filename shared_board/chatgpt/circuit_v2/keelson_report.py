"""KEELSON. Publish only anonymized measures after confirming the independent replay."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from keelson_counts import total,pin,verify
from placard_report import output,read,sha


def report(h):
    t=dict(runs=[],items=[])
    for i in (1,2,3):
        d=h/"v2keelson28"/str(i)
        x,y=[read(d/(p+".json"))for p in ("exam","repeat")]
        z=x["proof"];cfg=z["cfg"]
        assert z==y["proof"]and x["stamp"]==y["stamp"]==pin(z)
        assert cfg["seed"]==i and cfg["code"]["run"]==sha(Path(__file__).resolve().with_name("keelson_run.py"))
        data=[dict(seed=i,**r)for r in z["data"]]
        t["items"].extend(data)
        t["runs"].append(dict(seed=i,model=cfg["model"],parent=cfg["reference"],scripts=pin(cfg["code"]),
          exam=x["stamp"],repeat=sha(d/"repeat.json"),exam_ms=round(x["seconds"]*1000),
          repeat_ms=round(y["seconds"]*1000),items=pin(data)))
    t.update(total(**t))
    for k,g in t.items():
        for j in range(0,len(g),480):output(f"keelson_{k}_{j//480+1:03d}.csv",g[j:j+480])
    verify()


if __name__=="__main__":report(Path(sys.argv[1]))
