"""SAYSO. Validate replay, old decisions and practice receipts. Keep text private."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from sayso_counts import verify,ALL,FIELDS,pin,total
from hallpassr_cases import verify as practice
from sluice_report import read,sha
from report import output


from stanza_report import training
from sayso_cases import verify as changed


def report(h):
    table={k:[]for k in FIELDS}
    for i in (1,2,3):
        root=h/"v2sayso28"/str(i)
        if not all((root/a/"repeat.json").is_file()for a in ALL):continue
        stats=changed(i)
        notes=[None,practice(i),*(stats[a]for a in ALL[2:])]
        for a,note in zip(ALL,notes,strict=True):
            d=root/a
            x,y=(read(d/(v+".json"))for v in ("exam","repeat"))
            z=x["proof"];cfg=z["cfg"]
            assert z==y["proof"]and pin(z)==x["stamp"]==y["stamp"]
            assert cfg["code"]["evaluator"]==sha(Path(__file__).resolve().with_name("sayso_run.py"))
            assert (cfg["seed"],cfg["arm"])==(i,a)
            fitpath=d
            trained=cfg
            if a=="cross":
                fitpath=h/"v2stanza28"/str(i)/a
                base=read(fitpath/"exam.json")
                assert pin(base["proof"])==base["stamp"]and base["proof"]["data"]==z["data"][:5856]
                trained=base["proof"]["cfg"]
                assert all(trained[k]==cfg[k]for k in ("seed","arm","source","frozen","model","core"))
            log,meta=training(fitpath,i,a,trained,note)
            panel=[dict(seed=i,arm=a,**g)for g in z["data"]]
            table["items"].extend(panel)
            table["curve"].extend(log)
            table["runs"].append(dict(seed=i,arm=a,**meta,
              frozen=cfg["frozen"],code=pin(cfg["code"]),model=cfg["model"],parent=z["parent"],deck=cfg["deck"],
              cases=cfg["test"],curve=pin(log),items=pin(panel),exam=x["stamp"],repeat=sha(d/"repeat.json"),
              exam_ms=round(1000*x["seconds"]),repeat_ms=round(1000*y["seconds"])))
    table.update(total(**table))
    for k,group in table.items():
        for j in range(0,len(group),512):output(f"sayso_{k}_{j//512+1:03d}.csv",group[j:j+512])
    verify()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    report(Path(sys.argv[1]))
