"""A separate numerical audit of the answer-preference instrument."""
from pathlib import Path
import math
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report


def emit():
    summary=[]
    data=[]
    for p in sorted(report.DATA.glob("v2even*/result.json")):
        d=report.read(p.relative_to(report.DATA))
        run=d["run"]
        assert p.parent.name=="v2even"+d["device"]+run and d["device"] in ("cpu","cuda")
        parent,=report.DATA.glob("v2workspace*/"+run+".json")
        assert report.read(parent.relative_to(report.DATA))["progress"][-1]["sha256"]==d["weights"]
        report.read("v2books/duty.json")
        assert d["source"]==report.FILES["v2books/duty.json"]
        rows=d.pop("rows")
        assert len(rows)==26
        for r in rows:
            assert math.isfinite(r["logit"]) and math.isfinite(r["cost"]) and math.isfinite(r["cost64"])
            assert r["first"]<=r["scores"]<=r["n"] and r["ties"]+r["scores"]==r["n"]
            data.append(dict(run=run,device=d["device"],**r))
        cost,raw,logit=[max(t[k] for t in rows) for k in ("cost","cost64","logit")]
        diff=sum(r["different"] for r in rows)
        identical=[t for t in rows if t["layout"] in ("adjacent","duplicated") or t["layout"].endswith("_twins")]
        strict=sum(r["scores"] for r in identical)
        summary.append(dict(**d,max_cost=cost,max_double=raw,max_logit=logit,strict=strict,
                            identical_n=sum(t["n"] for t in identical),changed=diff,
                            exact=not (strict or max(t["logit"] for t in identical)),
                            numerical=not diff and cost<=.001 and logit<=.0001))
    if summary:
        report.output("books_even.csv",summary)
        report.output("books_even_batch.csv",data)
    print("EVEN",len(summary),"fits by device",len(data),"comparisons")


if __name__=="__main__":
    emit()
