"""HANGTAGR. Replay checks, anonymous case rows and update summaries."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import hangtagr_counts as counts
import hangtagr_run as replay
from hangtagr_run import (learn,read,sha,pin,fit,place,fingerprint,code,patch)
from report import output


def collect(h):
    assert counts.ARMS==replay.ARMS
    table={k:[]for k in counts.FIELDS}
    for i in (1,2,3):
        if not all((place(h,i,a)/"repeat.json").exists()for a in replay.ARMS):continue
        source=replay.reference(h,i)
        start,meta=fit.load(h,i,"guide")
        for a in replay.ARMS:
            tag=dict(seed=i,arm=a)
            d=place(h,i,a)
            x,y=(read(d/f"{p}.json")for p in ("exam","repeat"))
            z=x["proof"]
            assert z==y["proof"]and pin(z)==x["stamp"]==y["stamp"]
            cfg=z["cfg"]
            assert cfg["arm"]==a and cfg["seed"]==i and cfg["code"]==code()and cfg["ref"]==source
            assert fingerprint(patch(h,i,a,start).state_dict())==cfg["model"]
            curve=[]
            if a in learn.ARMS:
                f,u=learn.load(h,i,a)
                assert fingerprint(f.state_dict())==cfg["model"]
                evidence=dict(steps=len(u["rows"]),fit_ms=round(u["seconds"]*1000),adjust=u["cfg"]["extra"],
                          file=u["mark"]["file"],origin=u["cfg"]["first"],replay=u["replay"],
                          practice=u["cfg"]["practice"],fit=sha(d/"fit.json"),pre=sha(d/"pre.json"))
                for j in range(0,len(u["rows"]),80):
                    block=u["rows"][j:j+80]
                    curve.append(dict(**tag,j=block[-1]["j"],model=block[-1]["model"],optimizer=block[-1]["optimizer"],
                          **{s:sum(q[s]for q in block)for s in ("choice","live","query","posted","linked","valid","n","pad")},
                          **{s:round(sum(q[s]for q in block)*1.e6/80)for s in ("loss","norm","seen")}))
            else:
                evidence=dict(steps=0,fit_ms=0,adjust=0,file="none",origin=fingerprint(start.state_dict()),replay=0,
                                          practice="none",fit="none",pre="none")
            details=dict(items=[dict(**tag,**q)for v in z["items"]for q in v["items"]],
                     standard=[dict(q,**tag)for v in z["standard"]for q in v["data"]],
                     earlier=[dict(**tag,**v)for v in z["previous"]],curve=curve)
            for k,vs in details.items():table[k].extend(vs)
            table["runs"].append(dict(**tag,model=cfg["model"],source=source,code=pin(code()),**evidence,
                opening=z["before"],exam=x["stamp"],repeat=sha(d/"repeat.json"),
                exam_ms=round(1000*x["seconds"]),repeat_ms=round(1000*y["seconds"]),
                **{k:pin(v)for k,v in details.items()}))
    table.update(counts.total(**table))
    for k,vs in table.items():
        for j in range(0,len(vs),576):output(f"hangtagr_{k}_{j//576+1:03d}.csv",vs[j:j+576])
    counts.verify()


if __name__=="__main__":
    fit.setup()
    collect(Path(sys.argv[1]))
