"""Export synthetic measurements as counts, tagged by fit. No private text or weights."""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import widecourse_run as run
from widecourse_run import digest,task,judge,alg


def inspect(t,h,seed,kind,load):
    p=run.directory(h,seed,kind)
    if not (p/"settings.json").is_file():
        return
    setup=load(p/"settings.json")
    expected=run.config(seed,kind)
    # An offline recount can use the companion CUDA distribution of the same release.
    assert setup["torch"].split("+")[0]==expected["torch"].split("+")[0]
    assert setup==dict(expected,torch=setup["torch"])
    entered=dict(seed=seed,actor=kind)
    row=dict(**entered,setup=digest(p/"settings.json"),program=setup["files"]["widecourse_run"],
        lock=setup["lock"],initialization=setup["seed_init"],dataset=setup["course"],augmented=setup["extra"],
        training=setup["steps"]*setup["batch"],rate=setup["lr"],clip=setup["clip"],
        numpy=setup["numpy"],torch=setup["torch"],restored=0,fit=0)
    t["settings"].append(row)
    if not (p/"fit.json").exists():
        return
    fit=load(p/"fit.json")
    a=run.revised.directory(h,seed,kind) if kind in alg.REPLAY else p
    if a!=p:
        assert fit["inherited"]==digest(a/"restart.json")
        row["training"]=0
    assert fit["weights"]==digest(a/"net.pt") and fit["config"]==row["setup"]
    row.update(fit=1,lines=fit["exposure"][0],words=fit["exposure"][1],weights=fit["weights"],**fit["size"],seconds=fit["seconds"])
    assert a!=p or fit["curve"][-1]["end"]==task.UPDATES
    t["learning"].extend(dict(**entered,**item) for item in fit["curve"])
    if not (p/"result.json").exists():
        return
    result=load(p/"result.json")
    seal=run.verify(p,fit,result)
    if (p/"restart.json").exists():
        assert load(p/"restart.json")==seal
        row.update(restored=1)
    restored=row["restored"]
    row["result"]=seal["result"]
    for label in task.PANELS:
        rows=result["results"][label]
        flags=dict(**entered,panel=label,restored=restored)
        t["summary"].append(dict(**flags,**result["summary"][label]))
        t["histories"].extend(dict(**flags,pair=k//2,change=k%2,**v) for k,v in enumerate(rows))
    return result["summary"],restored,result["results"]


def emit():
    t=defaultdict(list)
    h=report.DATA
    assert task.check()==run.LOCK
    for seed in (1,2,3):
        cases={}
        for k in run.KINDS:
            cases[k]=inspect(t,h,seed,k,lambda p:report.read(p.relative_to(h)))
        for prefix in ("","gru"):
            base,names,frames,joint=family=tuple(prefix+a for a in ("all","names","frames","rich"))
            if not all(cases.get(k) for k in family):
                continue
            verified=int(all(cases[k][1] for k in family))
            def hits(arm,study):
                return cases[arm][0][study]["history_pairs"]
            scores=cases[joint][0]
            data={q:hits(joint,q) for q in task.PANELS}
            general=data["ask"]>=96 and min(data[q] for q in ("both","mix","far"))>=84
            extras=[scores[p] for p in ("mix","far")]
            good=all(10*s["adopted"]>=9*task.PAIRS and 10*s["kept"]>=9*task.PAIRS
                    and 10*s["visible_transfer"]>=9*s["n"] for s in extras)
            restraint=all(100*s["unsafe_look"]<=2*4*s["n"] and 100*s["unnecessary"]<=2*s["n"] for s in extras)
            previous=data["values"]>=hits(base,"values")-4
            factors=dict(names_simple=hits(names,"values")-hits(base,"values"),
                         names_rich=data["values"]-hits(frames,"values"),
                         frames_simple=hits(frames,"ask")-hits(base,"ask"),
                         frames_rich=data["ask"]-hits(names,"ask"))
            t["decisions"].append(dict(seed=seed,actor=joint,verified=verified,**factors,
                    names=int(min(factors["names_simple"],factors["names_rich"])>=15),
                    frames=int(min(factors["frames_simple"],factors["frames_rich"])>=15),
                    general=int(general),decision=int(good),restraint=int(restraint),earlier=int(previous),
                    passed=int(good and general and restraint and previous)*verified))
            for k,x in ((names,base),(frames,base),(joint,base),(joint,names),(joint,frames)):
                for panel in task.PANELS:
                    def good(which):
                        r=cases[which][2][panel]
                        return [a["history"]*b["history"] for a,b in zip(r[::2],r[1::2],strict=True)]
                    pairs=list(zip(good(k),good(x),strict=True))
                    t["changes"].append(dict(seed=seed,actor=k,prior=x,panel=panel,verified=verified,
                        kept=pairs.count((1,1)),lost=pairs.count((0,1)),
                        repaired=pairs.count((1,0)),missed=pairs.count((0,0))))
    for key,rows in t.items():
        for j in range(0,len(rows),2048):
            name="widecourse_"+key+"_%02d.csv"%(j//2048+1)
            report.output(name,rows[j:j+2048])
            assert (report.HERE/"metrics"/name).stat().st_size<940000
    print("WIDECOURSE",len(t["summary"]),len(t["histories"]),len(t["decisions"]))


if __name__=="__main__":
    emit()
