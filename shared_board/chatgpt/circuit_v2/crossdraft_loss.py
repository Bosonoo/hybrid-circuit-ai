"""CROSSDRAFT. Check every training update against its counterpart before actual free writing."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import crossdraft_train as fit
from crossdraft_train import ARMS,DECK,pin,sha,read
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
    assert cfg["course"]==fit.proof(i,a)[0]and cfg["practice"]==list(fit.proof(i,a))
    first=check["checks"][a]["first"]
    assert all(end["tape"][0][k]==v for k,v in first.items())
    assert 0<early["upper"]<=3600 and end["repeat"]==10
    fit.check_manifest(end["tape"],i,a)
    assert early["mark"]["file"]==sha(d/"step100.pt")and end["mark"]["file"]==sha(d/"step640.pt")
    assert end["mark"]["model"]==end["tape"][-1]["model"]
    assert cfg["adjust"]==fit.TRAIN and check["checks"][a]["first"]["prefix_equal"]
    run=[]
    for row in end["tape"]:
        margin=row.get("margins",[[0]*2]*2)
        scores=row.get("likelihoods",[[0]*4]*2)
        for v,t in zip(margin,scores,strict=True):
            assert abs(t[0]-t[1]-v[0])<1.e-4 and abs(t[2]-t[3]-v[1])<.001
        charge=row.get("pressure",[0.,0.])[ARMS.index(a)]*fit.teach.GAIN
        assert abs(charge-row["charge"])<1.e-4 and abs(row["main"]+charge-row["cost"])<1.e-4
        run.append(dict(seed=i,arm=a,**{k:row[k]for k in ("j","ticks","live","pieces","marked",
            "prompt","precise","source","lesson","aligned","plain","written","rehearsal","retained")},loss=round(row["cost"]*1.e6),grad=round(row["grad"]*1.e6),
            return_grad=round(row["return_grad"]*1.e9),return_norm=round(row["return_norm"]*1.e9),
            main=round(row["main"]*1.e6),charge=round(row["charge"]*1.e6),step=round(row["change"]*1.e9),
            guided=row.get("pair_hash","none"),extra=row.get("counter_ticks",0),
            nonpad=row.get("nonpad",0),fork=row.get("fork",0),doses=row.get("pair_tokens",0),
            **{stem+str(k):round(z*1.e6) for k,p in enumerate(scores)
               for stem,z in zip(("right_first","wrong_first","right_all","wrong_all"),p,strict=True)},
            **{stem+str(k):round(z*1.e6) for k,p in enumerate(margin)
               for stem,z in zip(("entry","through"),p,strict=True)},
            **{stem+"_wins":sum(p[k]>0 for p in margin)for k,stem in enumerate(ARMS)},
            ordinary=row["ordinary"],joint=row["joint"],gradient=row.get("gradients","none"),
            terms=pin(row["terms"]),sample=pin(row["samples"]),weights=row.get("model","none"),
            optim=row.get("optim","none"),probe=int("different"in row),changed=row.get("different",0),
            routes=row.get("source_delta",0),diff=round(row.get("delta",0.)*1.e6)))
    return dict(seed=i,arm=a,extra=sum(u["extra"]for u in run),guided=pin([r["guided"]for r in run if r["extra"]]),total=cfg["total"],adjust=cfg["adjust"],selector=cfg["selector"]["filter"],old=cfg["reference"],legacy=cfg["legacy"],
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
        control,=[q for q in previous("fits","playroom")if q["seed"]==i and q["arm"]=="aligned"]
        policy=[q for q in previous("steps","playroom")if q["seed"]==i and q["arm"]=="aligned"]
        assert len(policy)==fit.STEPS
        opposite=None
        for a in ARMS:
            r,log=course(home,i,a)
            assert r["adjust"]==fit.TOTAL[a]
            assert all(r[k]==control[k]for k in ("total","selector","old","legacy","anchor","prior","alpha",
                                                "material","course","parent","deck"))
            assert r["series"]!=control["series"]and r["fixed"]==control["fixed"]and r["start"]==control["start"]
            assert r["guided"]==fit.GUIDED[i-1][0]and r["extra"]==fit.GUIDED[i-1][1]
            dose=[[v[k]for k in ("guided","extra","fork","doses","nonpad")]for v in log]
            if opposite is not None:assert opposite==dose
            opposite=dose
            assert all(all(u[k]==v[k]for k in ("j","ticks","live","pieces","marked","lesson","plain","rehearsal",
                              "ordinary","sample"))for u,v in zip(policy,log,strict=True))
            assert log[0]["main"]==policy[0]["loss"]
            assert all(log[0][k]==policy[0][k]for k in ("terms","prompt","precise","source"))
            runs.append(r);updates.extend(log)
            print("CROSSDRAFT",i,a,r["adjust"],r["pre_ms"],r["fit_ms"],r["peak"],r["temperature"],flush=True)
    assert runs
    output("crossdraft_fits_001.csv",runs)
    for k in range(0,len(updates),320):
        output(f"crossdraft_steps_{k//320+1:03d}.csv",updates[k:k+320])


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    report(Path(sys.argv[1]))
