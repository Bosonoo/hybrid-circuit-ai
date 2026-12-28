"""FULLSPAN. Export reproducible aggregate evidence and label-free stream receipts."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import fullspan_counts as audit
from fullspan_run import pin,sha,read,packet,code,ARMS,EVAL,fit
from report import output
from loom_counts import rows as public


def report(home):
    table=dict(fits=[],steps=[],runs=[],items=[])
    for i in (1,2,3):
        if not packet(home,i,EVAL[-1],"repeat").exists():continue
        for a in ARMS:
            folder=fit.folder(home,i,a)
            settings=read(folder/"fit.json")["cfg"]
            model,x,y=fit.load(home,i,a,settings["input"])
            assert fit.digest(model.state_dict())==y["history"][-1]["net"]
            rows=[dict(seed=i,arm=a,**q)for q in y["history"]]
            table["steps"].extend(rows)
            params={k:settings[k]for k in (
              "arm","seed","first","parameters","pieces","size","total","steps","examples","distinct",
              "order","tokens","version","start","clip")}
            table["fits"].append(dict(**params,**settings["input"],scripts=pin(settings["code"]),
                ticks=settings["slots"],alpha=round(settings["lr"]*1.e8),
                replay=10,updates=pin(rows),last=rows[-1]["net"],resume=x["mark"]["hash"],
                final=y["mark"]["hash"],proof=pin(settings),ms=round(1000*(x["seconds"]+y["seconds"]))))
        for a in EVAL:
            f=packet(home,i,a,"exam")
            g=packet(home,i,a,"repeat")
            x,y=read(f),read(g)
            p=x["proof"]
            branch=a.split("_")[0]
            choices=public("fits","staystitch")if branch=="full"else table["fits"]
            r,=[q for q in choices if q["seed"]==i and q["arm"]==branch]
            assert p==y["proof"]and x["stamp"]==y["stamp"]==pin(p)
            assert p["course"]==r["proof"]and r["final"]==p["read"]
            assert p["scripts"]==code()and p["seed"]==i and p["arm"]==a
            table["runs"].append(dict(seed=i,arm=a,reader=p["reader"],delta=p["delta"],final=p["read"],deck=p["deck"],tokens=p["ticks"],forward_us=round(x["forward_ns"]/1000),
                 repeat_us=round(y["forward_ns"]/1000),
                 scripts=pin(p["scripts"]),exam=x["stamp"],replay=sha(g),items=pin(p["data"]),
                 ms=round(x["seconds"]*1000),reverse=round(y["seconds"]*1000)))
            table["items"].extend(p["data"])
    table.update(audit.total(**table))
    for name,values in table.items():
        for k in range(0,len(values),256):output(f"fullspan_{name}_{k//256+1:03d}.csv",values[k:k+256])
    audit.verify()


if __name__=="__main__":
    fit.ready()
    report(Path(sys.argv[1]))
