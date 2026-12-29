"""PAIRWORK. Retain immutable starts, schedule and scores for both folded authors."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from pairwork_mask import trial,fit,pin,sha,setup,verify,room,gather,ARMS
from pairwork_marks import RATINGS
from worksheet_report import arm_rows
import pairwork_counts as c
from report import output

def measure(h,i,a,cfg):
    tag=dict(seed=i,arm=a)
    d=fit.workspace(h,i,a)
    z=verify(d/"check.json")
    assert z["parity"]["neutral"] and z["parity"]["causal"]
    params=z["cfg"]
    assert params["arm"]==a and params["training"]==fit.code()
    assert params["weights"]==[.25]*4
    start,end=[fit.read_phase(d,p,params)for p in ("pre","fit")]
    assert end["tape"][:110]==start["tape"]and end["replayed"]==10
    assert start["engine"]==end["engine"]==fit.device.GPU
    assert start["check"]==end["check"]==pin(z) and end["author"]==cfg["model"]
    assert end["mark"]["file"]==cfg["fit"]
    table=[]
    for step in end["tape"]:
        entry={k:step[k]for k in ("sample","ticks","live","pieces","correct","chat","written","starts",
                           "began","kept","later","raw","sources",*c.DOMAINS,*["hit_"+k for k in c.DOMAINS])}
        for k in ("grad","first","cost","delta"):
            entry[k]=round(step[k]*1.e9)if k in step else -1
        for k,x in enumerate(step["norms"]):entry["group"+str(k)]=round(x*1.e9)
        for k,x in enumerate(step["terms"]):entry["loss"+str(k)]=round(x*1.e9)
        for k in ("gradients","model","optim"):entry[k]=step.get(k,"none")
        table.append(dict(**tag,step=step["j"],**entry,disagree=step.get("disagreed",-1),stamp=pin(step)))
    weights={k:round(100*w)for k,w in zip(c.DOMAINS,params["weights"],strict=True)}
    logs=dict(**tag,author=cfg["model"],parent=cfg["original"],course=params["source"]["course"],
           training=pin(params),total=params["total"],tuned=params["adjust"],**weights,
           initial=verify(fit.workspace(h,i,"again")/"check.json")["cfg"]["first"],cache=params["checkpoint"],basis=params["basis"],start=params["first"],
           calibration=pin(z["parity"]),checks=z["parity"]["correct"],prior=params["pack"],
           step100=start["mark"]["file"],final=cfg["fit"],steps=pin(table),replay=end["replayed"],
           warm=max(start["warm"],end["warm"]),peak=max(start["peak"],end["peak"]),
           pre_ms=round(1000*start["seconds"]),fit_ms=round(1000*end["seconds"]))
    return logs,table


def review(h,i,options):
    code,grades=options
    story,keys,ranks,digest,old=gather(h,i)
    assert code==digest and len(ranks)==len(grades.split())
    marks=old.copy()
    for key,n in ranks.items():
        s=grades.split()[n-1]
        assert len(s)==4 and set(s)<={"0","1"}
        marks[key]=int(s,2)
    ranks.update({key:n+len(ranks) for n,key in enumerate(sorted(old),1)})
    data={k:[]for k in c.RAW}
    for a in ARMS:
        source,v,q=arm_rows(i,a,story[a],keys,ranks,marks,digest)
        data["origins"].append(source)
        data["visits"].extend(v)
        data["answers"].extend(q)
        summary,tape=measure(h,i,a,story[a][0])
        data["training"].append(summary)
        data["steps"].extend(tape)
    return data


def report(h):
    data={k:[]for k in c.RAW}
    for i,options in sorted(RATINGS.items()):
        for k,v in review(h,i,options).items():data[k].extend(v)
    assert data["origins"]
    data.update(c.aggregate(**data))
    for k,v in data.items():
        for j in range(0,len(v),480):output(f"pairwork_{k}_{j//480+1:03d}.csv",v[j:j+480])
        assert list(c.rows(k,c.STUDY))==v,k
    c.verify()


if __name__=="__main__":
    setup()
    report(Path(sys.argv[1]))
