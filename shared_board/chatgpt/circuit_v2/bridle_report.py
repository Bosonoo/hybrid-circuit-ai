"""BRIDLE. Re-check four fits on one common parent and export replay receipts."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import bridle_counts as audit
from bridle_run import pin,sha,read,packet,code,ARMS,fit,restore
from report import output


def report(home):
    table=dict(fits=[],steps=[],runs=[],items=[])
    for i in (1,2,3):
        if not packet(home,i,ARMS[0],"repeat").exists():continue
        for a in ARMS:
            folder=fit.folder(home,i,a)
            settings=read(folder/"fit.json")["cfg"]
            model,x,y=restore(home,i,a,settings["input"])
            assert fit.digest(model.state_dict())==y["history"][-1]["net"]
            rows=[dict(seed=i,arm=a,**q)for q in y["history"]]
            table["steps"].extend(rows)
            params={k:settings[k]for k in (
              "arm","seed","first","total","steps","examples","course","tape","observed","vocabulary",
              "order","batch","version","start","rate","paired","labels","decay")}
            table["fits"].append(dict(**params,**settings["input"],scripts=pin(settings["files"]),
                parameters=129,previous=1042,ticks=fit.MAX,clip=1,
                replay=10,updates=pin(rows),last=rows[-1]["net"],resume=x["mark"]["hash"],
                final=y["mark"]["hash"],proof=pin(settings),ms=round(1000*(x["seconds"]+y["seconds"]))))
        for a in ARMS:
            f=packet(home,i,a,"exam")
            g=packet(home,i,a,"repeat")
            x,y=read(f),read(g)
            p=x["proof"]
            r,=[q for q in table["fits"]if q["seed"]==i and q["arm"]==a]
            assert p==y["proof"]and x["stamp"]==y["stamp"]==pin(p)
            assert p["course"]==r["proof"]and r["final"]==p["read"]
            assert p["scripts"]==code()and p["seed"]==i and p["arm"]==a
            table["runs"].append(dict(seed=i,arm=a,final=p["read"],deck=p["deck"],tokens=p["ticks"],delta=p["delta"],forward_us=round(x["forward_ns"]/1000),
                 repeat_us=round(y["forward_ns"]/1000),
                 scripts=pin(p["scripts"]),exam=x["stamp"],replay=sha(g),items=pin(p["data"]),
                 ms=round(x["seconds"]*1000),reverse=round(y["seconds"]*1000)))
            table["items"].extend(p["data"])
    table.update(audit.total(**table))
    for name,values in table.items():
        for k in range(0,len(values),256):output(f"bridle_{name}_{k//256+1:03d}.csv",values[k:k+256])
    audit.verify()


if __name__=="__main__":
    fit.ready()
    report(Path(sys.argv[1]))
