"""HANGTAG. Accept only prior-replayed numerical results and share collapsed probes."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import hangtag_run as run
import hangtag_counts as audit
from hangtag_run import pin,read,sha,folder,code
from report import output


def collect(h):
    assert audit.CUTS==run.CUTS
    table=dict(runs=[],items=[])
    for i in (1,2,3):
        d=folder(h,i)
        if not (d/"repeat.json").is_file():continue
        x,y=(read(d/f"{p}.json")for p in ("exam","repeat"))
        z=x["proof"];cfg=z["cfg"]
        assert z==y["proof"]and x["stamp"]==y["stamp"]==pin(z)
        assert cfg["code"]==code()and cfg["seed"]==i
        data=[]
        for v in z["items"]:
            t={k:y for k,y in v.items()if k not in ("measures","place")}
            for cut in run.CUTS:
                data.append(dict(seed=i,cut=cut,**t,actual_place=v["place"],**v["measures"][cut]))
        table["items"].extend(data)
        table["runs"].append(dict(seed=i,**{k:cfg["source"][k]for k in ("vote","reader","trace")},
            source=pin(cfg["source"]["source"]),code=pin(cfg["code"]),items=pin(data),opening=cfg["pre"],
            exam=x["stamp"],repeat=sha(d/"repeat.json"),
            exam_ms=round(x["seconds"]*1000),repeat_ms=round(y["seconds"]*1000)))
    table.update(audit.total(**table))
    for k,vs in table.items():
        for j in range(0,len(vs),576):output(f"hangtag_{k}_{j//576+1:03d}.csv",vs[j:j+576])
    audit.verify()


if __name__=="__main__":
    run.fit.setup()
    collect(Path(sys.argv[1]))
