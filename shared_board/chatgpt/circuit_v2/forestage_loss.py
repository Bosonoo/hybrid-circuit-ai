"""FORESTAGE. Check every training update against its counterpart before actual free writing."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import forestage_train as fit
import longkeel_loss as original
from forestage_train import ARMS,pin,sha,read
from longkeel_train import DECK,COUNTS
from report import output
from loom_counts import rows as previous


def course(home,i,a):
    if a=="compact":return original.course(home,i,"twelve")
    d=fit.place(home,i,a)
    early,end=[read(d/(z+".json"))for z in ("pre","fit")]
    check=read(d.parent/f"check{i}.json")
    cfg=end["cfg"]
    assert early["cfg"]==cfg and cfg["code"]==fit.code() and cfg["arm"]==a and cfg["i"]==i
    assert early["tape"]==end["tape"][:110]and check["checks"][a]["cfg"]==cfg
    assert cfg["exchange"]==list(COUNTS[i-1])and cfg["deck"]==DECK
    assert cfg["course"]==fit.proof(i,a)[0]and cfg["practice"]==list(fit.proof(i,a))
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
            earliest=round(row["earliest"]*1.e9),weakest=round(row["weakest"]*1.e9),
            added=round(row["additional"]*1.e9),ordinary=row["ordinary"],joint=row["joint"],gradient=row.get("gradients","none"),
            terms=pin(row["terms"]),sample=pin(row["samples"]),weights=row.get("model","none"),
            optim=row.get("optim","none"),probe=int("different"in row),changed=row.get("different",0),
            routes=row.get("source_delta",0),diff=round(row.get("delta",0.)*1.e6)))
    return dict(seed=i,arm=a,layer=cfg["depth"],first=13-cfg["depth"],total=cfg["total"],adjust=cfg["adjust"],selector=cfg["selector"]["filter"],old=cfg["reference"],legacy=cfg["legacy"],
        anchor=cfg["original"],start=cfg["first"],prior=pin(cfg["original"]),fixed=cfg["fixed"],placement=pin(check),
        alpha=cfg["alphabet"],package=pin(fit.code()),material=pin(cfg["exchange"]),
        course=cfg["course"],parent=cfg["origin"],deck=DECK,model=end["mark"]["model"],series=pin(run),
        checkpoint=early["mark"]["file"],final=end["mark"]["file"],replay=end["repeat"],
        forecast=round(early["upper"]),pre_ms=round(early["seconds"]*1000),fit_ms=round(end["seconds"]*1000),
        peak=max(early["peak"],end["peak"]),temperature=max(early["warm"],end["warm"])),run


def compare(i,control,policy,r,log):
    assert r["adjust"]==control["adjust"]==49805009
    assert all(r[k]==control[k]for k in ("total","selector","old","legacy","anchor","prior","alpha",
               "material","parent","deck","start","fixed","layer","first"))
    assert r["series"]!=control["series"]and r["model"]!=control["model"]
    assert r["replay"]==control["replay"]==10
    assert len(log)==len(policy)==640
    for k in ("live","pieces","ordinary"):
        assert sum(t[k]for t in log)==sum(t[k]for t in policy)
    for j,(u,v)in enumerate(zip(policy,log,strict=True),1):
        assert all(u[k]==v[k]for k in ("j","ticks","marked","lesson","plain","rehearsal"))
        assert (u["sample"]!=v["sample"])==(j in fit.sites.plan(i))
        if j==1:assert all(u[k]==v[k]for k in u if k!="arm")
    assert not any(q["changed"]or q["routes"]for q in log if q["probe"])


def report(home):
    runs=[];updates=[]
    for i in (1,2,3):
        if not (fit.place(home,i,"broad")/"fit.json").is_file():continue
        control,policy=course(home,i,"compact")
        assert control==next(q for q in previous("fits","longkeel")if q["seed"]==i and q["arm"]=="twelve")
        assert policy==[q for q in previous("steps","longkeel")if q["seed"]==i and q["arm"]=="twelve"]
        r,log=course(home,i,"broad")
        compare(i,control,policy,r,log)
        runs.append(r);updates.extend(log)
        print("FORESTAGE",i,r["adjust"],r["pre_ms"],r["fit_ms"],r["peak"],r["temperature"],flush=True)
    assert runs
    output("forestage_fits_001.csv",runs)
    for k in range(0,len(updates),320):
        output(f"forestage_steps_{k//320+1:03d}.csv",updates[k:k+320])
    assert list(previous("fits","forestage"))==runs
    assert list(previous("steps","forestage"))==updates


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    report(Path(sys.argv[1]))
