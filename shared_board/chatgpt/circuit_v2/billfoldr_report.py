"""BILLFOLDR. Verify fresh process replay and emit evidence-only tables."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import billfoldr_counts as check
from billfoldr_run import fit,folder,code,sha,pin,read,TESTS
from report import output


def report(h):
    assert TESTS==check.TESTS
    table=dict(runs=[],items=[])
    for i in (1,2,3):
        d=folder(h,i)
        if not (d/"repeat.json").exists():continue
        x,y=(read(d/f"{p}.json")for p in ("exam","repeat"))
        z=x["proof"];meta=z["cfg"]
        assert z==y["proof"]and x["stamp"]==y["stamp"]==pin(z)
        assert meta["seed"]==i and meta["code"]==code()
        items=[dict(seed=i,**v)for b in z["results"]for v in b["items"]]
        table["items"].extend(items)
        table["runs"].append(dict(seed=i,ref=meta["ref"],model=meta["model"],code=pin(code()),
                    exam=x["stamp"],repeat=sha(d/"repeat.json"),items=pin(items),
                    exam_ms=round(x["seconds"]*1000),repeat_ms=round(y["seconds"]*1000)))
    table.update(check.total(**table))
    for k,vs in table.items():
        for j in range(0,len(vs),576):output(f"billfoldr_{k}_{j//576+1:03d}.csv",vs[j:j+576])
    check.verify()


if __name__=="__main__":
    fit.setup()
    report(Path(sys.argv[1]))
