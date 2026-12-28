"""PLOTPOINT. Check every training update against its counterpart before actual free writing."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import plotpoint_train as fit
from plotpoint_train import ARMS,DECK,pin,sha,read
from report import output
from loom_counts import rows as previous


def course(home,i,a):
    d=fit.place(home,i,a)
    early,end=[read(d/(z+".json"))for z in ("pre","fit")]
    check=read(d.parent/f"check{i}.json")
    cfg=end["cfg"]
    assert early["cfg"]==cfg and cfg["code"]==fit.code() and cfg["arm"]==a and cfg["i"]==i
    assert early["tape"]==end["tape"][:110]and check["checks"][a]["cfg"]==cfg
    assert cfg["exchange"]==list(fit.COUNTS[i-1])and cfg["deck"]==DECK
    assert cfg["course"]==fit.PINS[i-1][ARMS.index(a)]
    first=check["checks"][a]["first"]
    assert all(end["tape"][0][k]==v for k,v in first.items())
    assert 0<early["upper"]<=3600 and end["repeat"]==10
    fit.check_manifest(end["tape"],i,a)
    assert early["mark"]["file"]==sha(d/"step100.pt")and end["mark"]["file"]==sha(d/"step640.pt")
    assert end["mark"]["model"]==end["tape"][-1]["model"]
    run=[]
    for row in end["tape"]:
        run.append(dict(seed=i,arm=a,**{k:row[k]for k in ("j","ticks","live","pieces","marked",
            "prompt","precise","source","lesson","aligned","plain","written","rehearsal","retained")},loss=round(row["cost"]*1.e6),grad=round(row["grad"]*1.e6),
            return_grad=round(row["return_grad"]*1.e9),return_norm=round(row["return_norm"]*1.e9),
            **{k:v for k,v in row.items()if k.startswith(("branch_","offset_"))or k in ("placement","changing")},
            terms=pin(row["terms"]),sample=pin(row["samples"]),weights=row.get("model","none"),
            optim=row.get("optim","none"),probe=int("different"in row),changed=row.get("different",0),
            routes=row.get("source_delta",0),diff=round(row.get("delta",0.)*1.e6)))
    return dict(seed=i,arm=a,layer=12,first=0,total=cfg["total"],adjust=cfg["adjust"],selector=cfg["selector"]["filter"],old=cfg["reference"],legacy=cfg["legacy"],
        anchor=cfg["original"],start=cfg["first"],prior=pin(cfg["original"]),fixed=cfg["fixed"],placement=pin(check),
        alpha=cfg["alphabet"],package=pin(fit.code()),material=pin(cfg["exchange"]),
        course=cfg["course"],parent=cfg["origin"],deck=DECK,model=end["mark"]["model"],series=pin(run),
        checkpoint=early["mark"]["file"],final=end["mark"]["file"],replay=end["repeat"],
        forecast=round(early["upper"]),pre_ms=round(early["seconds"]*1000),fit_ms=round(end["seconds"]*1000),
        peak=max(early["peak"],end["peak"]),temperature=max(early["warm"],end["warm"])),run


def report(home):
    runs=[];updates=[]
    for i in (1,2,3):
        if not all((fit.place(home,i,a)/"fit.json").is_file()for a in ARMS):continue
        (orig,left),(varied,right)=[course(home,i,a)for a in ARMS]
        for k in ("total","adjust","start","parent","selector","alpha","material","legacy","layer","fixed"):
            assert orig[k]==varied[k]
        assert orig["course"]==varied["course"]and orig["model"]!=varied["model"]
        keys=("j","sample","ticks","live","pieces","marked","lesson","plain","rehearsal")
        assert all(all(u[k]==v[k]for k in keys)for u,v in zip(left,right,strict=True))
        old,=[v for v in previous("fits","workorder")if v["arm"]=="need"and v["seed"]==i]
        for k in ("start","course","selector","alpha","prior","fixed","total","adjust","old"):
            assert orig[k]==old[k]
        from workorder_loss import course as base
        teacher,matched=base(home,i,"need")
        assert teacher["model"]==old["model"]
        for j,(u,v,w)in enumerate(zip(left,right,matched,strict=True)):
            assert u["placement"]==v["placement"]and all(u[k]==w[k]for k in keys)
            if j==0:assert u["weights"]==v["weights"]==w["weights"]and u["optim"]==v["optim"]==w["optim"]
        runs.extend((orig,varied))
        updates.extend(left+right)
        for x,rows in zip((orig,varied),(left,right),strict=True):
            print("PLOTPOINT",x["seed"],x["arm"],"loss",sum(r["loss"]for r in rows[-80:])/80.e6,
                  "teacher",sum(r["written"]for r in rows[-80:]),sum(r["plain"]for r in rows[-80:]),
                  "seconds",(x["pre_ms"]+x["fit_ms"])*.001,flush=True)
    assert runs
    output("plotpoint_fits_001.csv",runs)
    for k in range(0,len(updates),320):
        output(f"plotpoint_steps_{k//320+1:03d}.csv",updates[k:k+320])


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    report(Path(sys.argv[1]))
