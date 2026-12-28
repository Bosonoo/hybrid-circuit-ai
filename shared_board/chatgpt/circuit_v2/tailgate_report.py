"""TAILGATE. Check each calibration and replay before publishing anonymous measurements."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from tailgate_run import f,code,fit,pin,read,sha,ARMS
import tailgate_counts as count
from report import output


def report(h):
    table=dict(runs=[],items=[],history=[],curve=[],extras=[])
    for i in (1,2,3):
        if not all((f.place(h,i,a)/"repeat.json").exists()for a in ARMS):continue
        for a in ARMS:
            d=f.place(h,i,a)
            _,g=f.load(h,i,a)
            early=read(d/"pre.json")
            cfg=g["cfg"]
            x,y=(read(d/f"{v}.json")for v in ("exam","repeat"))
            z=x["proof"]
            assert z==y["proof"]and x["stamp"]==y["stamp"]==pin(z)
            assert z["cfg"]["code"]==code()and z["cfg"]["source"]==g["mark"]["hash"]
            assert i==z["cfg"]["i"]and a==z["cfg"]["arm"]
            tag=dict(seed=i,course=a)
            items=[dict(**tag,**r)for b in z["results"]for r in b["data"]]
            earlier=[dict(**tag,**r)for r in z["earlier"]]
            test=[dict(**tag,**r)for r in z["challenge"]]
            table["extras"].extend(test)
            graph=[]
            def add(k,v):
                graph.append(dict(**tag,j=k,ordinary=v[0],active=v[1],withdraw=v[2]))
            add(0,cfg["before"])
            for r in g["records"]:
                if "miss"in r:add(r["j"],r["miss"])
            fields={k:cfg[k]for k in ("start","old","features","origin","steps","adjust")}
            table["runs"].append(dict(**tag,**fields,source=pin(cfg["source"]),final=g["mark"]["file"],
                weights=g["records"][-1]["model"],replay=g["replay"],fit=sha(d/"fit.json"),exam=x["stamp"],
                code=pin(code()),repeat=sha(d/"repeat.json"),items=pin(items),prior=pin(earlier),curve=pin(graph),extras=pin(test),
                fit_ms=round((g["seconds"]+early["seconds"])*1000),exam_ms=round(x["seconds"]*1000),
                repeat_ms=round(y["seconds"]*1000)))
            table["items"].extend(items)
            table["history"].extend(earlier)
            table["curve"].extend(graph)
    table.update(count.total(**table))
    for k,v in table.items():
        for j in range(0,len(v),576):output(f"tailgate_{k}_{j//576+1:03d}.csv",v[j:j+576])
    count.verify()


if __name__=="__main__":
    fit.setup()
    report(Path(sys.argv[1]))
