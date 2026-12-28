"""CROSSTIE. Keep all three logits arrays private, report derived margins only."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from crosstie_run import place,source,version,sha,pin,read,DECK,task
from crosstie_counts import contrast,total,verify
from report import output


def report(h):
    runs=[];items=[]
    for i in (1,2,3):
        p=place(h,i)
        if not (p/"repeat.json").is_file():continue
        x,y=[read(p/(s+".json"))for s in ("exam","repeat")]
        z=x["proof"]
        assert z==y["proof"]and pin(z)==x["stamp"]==y["stamp"]
        cfg=z["cfg"]
        assert cfg==dict(seed=i,source=pin(source(h,i)),deck=DECK,code=version())
        group=[]
        for b in z["answers"]:
            name,d=b["name"],b["depth"]
            triples=task.directions(name,d)
            for t in b["log"]:
                k=t["test"]
                for j,v in enumerate(t["panel"]):
                    n=2*(j//4)+j%2
                    form=(n//2+d+k//2)%4
                    group.append(dict(seed=i,arm=t["arm"],deck=name,depth=d,cut=t["cut"],test=k,j=j,
                         question=pin(triples[j][k]),wording=form,earlier=(n+k+d)%2,
                         state=b["state"],mark=pin(v),**contrast(v,k)))
        items.extend(group)
        runs.append(dict(seed=i,exam=x["stamp"],repeat=sha(p/"repeat.json"),deck=DECK,prior=cfg["source"],
             code=pin(cfg["code"]),items=pin(group),exam_ms=round(x["seconds"]*1000),
             repeat_ms=round(y["seconds"]*1000)))
    scores=total(runs,items)
    for k,v in dict(runs=runs,items=items,**scores).items():
        for j in range(0,len(v),480):output(f"crosstie_{k}_{j//480+1:03d}.csv",v[j:j+480])
    verify()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    report(Path(sys.argv[1]))
