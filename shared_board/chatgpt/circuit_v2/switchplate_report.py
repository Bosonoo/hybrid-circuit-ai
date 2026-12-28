"""SWITCHPLATE. Verify the private fits and reverse replays before summarising."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from switchplate_run import fit,c,old,code,read,sha,ARMS,DECK,pin
import switchplate_counts as count
from report import output


def report(h):
    table=dict(runs=[],items=[],curve=[],history=[])
    for i in (1,2,3):
        if not all((fit.place(h,i,a)/"repeat.json").exists()for a in ARMS):continue
        for a in ARMS:
            d=fit.place(h,i,a)
            x,y=[read(d/(p+".json"))for p in ("exam","repeat")]
            z=x["proof"];meta=z["cfg"]
            assert x["stamp"]==y["stamp"]==pin(z)and z==y["proof"]
            assert meta["scripts"]==code()and meta["deck"]==DECK and meta["older"]==pin(old.deck())
            _,g=fit.load(h,i,a)
            cfg=g["cfg"];q=read(d/"pre.json")
            assert meta["source"]==cfg["source"]and meta["model"]==g["mark"]["hash"]
            items=[dict(seed=i,course=a,**r)for block in z["results"]for r in block["data"]]
            prior=[dict(seed=i,course=a,**r)for r in z["earlier"]]
            curve=[]
            for j in range(0,c.STEPS,80):
                b=g["rows"][j:j+80]
                curve.append(dict(seed=i,course=a,last=j+80,loss=round(12500*sum(r["loss"]for r in b)),
                         **{k:sum(row[k]for row in b)for k in
                           ("n","open","valid","pad","live","posted","query","linked","choice")}))
            if a=="guide":
                indices={}
                for block in z["results"]:
                    row=block["data"][0];arm=row["arm"]
                    if arm not in ("sham","both")or row["panel"]not in ("ask","act"):continue
                    key=row["panel"],row["group"]
                    if arm=="both":indices[key]=block
                    else:
                        assert all(indices[key][k]==block[k]for k in ("pre","after","main","final"))
                assert len(indices)==8
            table["runs"].append(dict(seed=i,course=a,extra=cfg["extra"],steps=cfg["steps"],replay=g["replay"],
                  start=cfg["first"],view=cfg["source"]["view"],source=pin(cfg["source"]),practice=cfg["practice"],
                  endpoint=g["rows"][-1]["model"],checkpoint=g["mark"]["file"],fit=sha(d/"fit.json"),
                  code=pin(code()),exam=x["stamp"],repeat=sha(d/"repeat.json"),items=pin(items),prior=pin(prior),
                  curve=pin(curve),fit_ms=round(1000*(q["seconds"]+g["seconds"])),
                  exam_ms=round(1000*x["seconds"]),repeat_ms=round(1000*y["seconds"])))
            table["items"].extend(items)
            table["curve"].extend(curve)
            table["history"].extend(prior)
    table.update(count.total(**table))
    for k,v in table.items():
        for j in range(0,len(v),576):output(f"switchplate_{k}_{j//576+1:03d}.csv",v[j:j+576])
    count.verify()


if __name__=="__main__":
    fit.setup()
    report(Path(sys.argv[1]))
