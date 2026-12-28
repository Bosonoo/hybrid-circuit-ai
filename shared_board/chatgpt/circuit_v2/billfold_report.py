"""BILLFOLD. Reconcile policy and privileged evidence without publishing raw prompts."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from billfold_run import read,folder,fit,sha,pin,code,DECK
import billfold_counts as counts
from report import output


def compile_all(h):
    t=dict(runs=[],items=[],probes=[])
    for i in (1,2,3):
        d=folder(h,i)
        if not (d/"repeat.json").exists():continue
        x,y=(read(d/f"{p}.json")for p in ("exam","repeat"))
        z=x["proof"];g=z["cfg"]
        assert z==y["proof"]and pin(z)==x["stamp"]==y["stamp"]
        assert g["code"]==code()and g["seed"]==i and g["deck"]==DECK
        _,f=fit.load(h,i,"guide")
        assert g["model"]==f["mark"]["file"]and pin(f["cfg"]["source"])==g["source"]
        data=[];obs=[]
        for record in z["data"]:
            for v in record["items"]:
                a=v.copy()
                probes=a.pop("diagnostic")
                if probes:obs.append(dict(seed=i,j=len(obs),**probes))
                data.append(dict(seed=i,**a))
        t["items"].extend(data)
        t["probes"].extend(obs)
        t["runs"].append(dict(seed=i,code=pin(code()),source=g["source"],model=g["model"],deck=DECK,
                      exam=x["stamp"],repeat=sha(d/"repeat.json"),items=pin(data),probes=pin(obs),
                      exam_ms=round(1000*x["seconds"]),repeat_ms=round(1000*y["seconds"])))
    t.update(counts.total(**t))
    for k,v in t.items():
        for j in range(0,len(v),672):output(f"billfold_{k}_{j//672+1:03d}.csv",v[j:j+672])
    counts.verify()


if __name__=="__main__":
    fit.setup()
    compile_all(Path(sys.argv[1]))
