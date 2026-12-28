"""JOINERY. Check each checkpoint and repeated exchange before exporting numerical evidence."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import joinery_counts as counts
from joinery_run import fit,packet,ARMS,sha,pin,read,digest,code,DECK
from report import output


def report(h):
    table=dict(fits=[],steps=[],runs=[],items=[],request=[])
    for i in (1,2,3):
        if not all(packet(h,i,a,"repeat").exists()for a in ARMS):continue
        for a in fit.ARMS:
            path=fit.folder(h,i,a)
            cfg=read(path/"fit.json")["cfg"]
            model,x,y=fit.load(h,i,a,cfg["input"])
            steps=[dict(seed=i,arm=a,**r)for r in y["history"]]
            table["steps"].extend(steps)
            last=digest(model.state_dict())
            assert last==steps[-1]["net"]
            keep={k:cfg[k]for k in ("seed","arm","first","start","course","tape","observed","order",
                "questions","matched","locations","total","steps","examples","edited","contacts","comma","deck","rate","version","batch")}
            table["fits"].append(dict(**keep,**cfg["input"],parameters=sum(v.numel()for v in model.parameters()),
                       scripts=pin(cfg["files"]),last=last,replay=10,resume=x["mark"]["hash"],
                       final=y["mark"]["hash"],proof=pin(cfg),updates=pin(steps),ms=round((x["seconds"]+y["seconds"])*1.e3)))
        for a in ARMS:
            back=packet(h,i,a,"repeat")
            first,repeat=read(packet(h,i,a,"exam")),read(back)
            z=first["proof"]
            assert z==repeat["proof"]and pin(z)==first["stamp"]==repeat["stamp"]
            assert z["seed"]==i and z["arm"]==a and z["scripts"]==code()and z["deck"]==DECK
            table["items"].extend(z["data"])
            s=z["stories"]
            observed=[]
            if a==ARMS[0]:control=s["compare"]
            else:assert control==s["compare"]
            for surf in ("before","current"):
                if a==ARMS[0]:observed.extend(dict(**t,surface=surf)for t in control[surf])
                observed.extend(dict(**t,surface=surf)for t in s["results"][surf])
            table["request"].extend(observed)
            table["runs"].append(dict(seed=i,arm=a,parent=z["parent"],deck=DECK,final=z["read"],
                    delta=z["delta"],course=z["course"],tokens=z["ticks"],scripts=pin(z["scripts"]),
                    selected=pin(observed),retuned=z["retuned"],author=s["source"]["current"],
                    exam=first["stamp"],replay=sha(back),items=pin(z["data"]),
                    forward_us=round(first["forward_ns"]/1000),repeat_us=round(repeat["forward_ns"]/1000),
                    ms=round(first["seconds"]*1.e3),reverse=round(repeat["seconds"]*1.e3)))
    table.update(counts.total(**table))
    for name,rows in table.items():
        for k in range(0,len(rows),480):output(f"joinery_{name}_{k//480+1:03d}.csv",rows[k:k+480])
    counts.verify()


if __name__=="__main__":
    fit.ready()
    report(Path(sys.argv[1]))
