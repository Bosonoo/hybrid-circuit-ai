"""Export synthetic measurements as counts, tagged by fit. No private text or weights."""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import sourcebookr_run as run
from sourcebookr_run import digest,task,judge,alg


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
    row=dict(**entered,setup=digest(p/"settings.json"),program=setup["files"]["sourcebook_run"],
        lock=setup["lock"],initialization=setup["seed_init"],dataset=setup["course"],
        training=setup["steps"]*setup["batch"],rate=setup["lr"],clip=setup["clip"],
        numpy=setup["numpy"],torch=setup["torch"],restored=0,fit=0)
    t["settings"].append(row)
    if not (p/"fit.json").exists():
        return
    fit=load(p/"fit.json")
    a=run.prior.directory(h,seed,kind) if kind in run.prior.alg.KINDS else p
    if a!=p:
        assert fit["inherited"]==digest(a/"restart.json")
        row["training"]=0
    assert fit["weights"]==digest(a/"net.pt") and fit["config"]==row["setup"]
    row.update(fit=1,weights=fit["weights"],**fit["size"],seconds=fit["seconds"])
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
        for k,base,fake in (("split","circuit","sham"),("grusplit","gru","grusham")):
            if not all(cases.get(m) for m in (k,base,fake,"shuffle")):
                continue
            m=cases[k][0]
            marks=judge.verdict(m,cases["shuffle"][0])
            win=all(m["values"]["history_pairs"]>=cases[x][0]["values"]["history_pairs"]+20 for x in (base,fake))
            new=all(m["ask"]["history_pairs"]>=cases[x][0]["ask"]["history_pairs"]+12 for x in (base,fake))
            transfer=100*m["fresh"]["history_pairs"]>=task.PAIRS*65
            verified=int(all(cases[s][1] for s in (base,k,fake,"shuffle")))
            adopted=m["values"]["mistake"]+10<=cases[base][0]["values"]["mistake"]
            retained=all(m["values"][s]+3>=cases[base][0]["values"][s] for s in ("visible","outside"))
            t["decisions"].append(dict(seed=seed,actor=k,verified=verified,
               **{key:int(v) for key,v in marks.items()},stable=int(win),gain=int(new),
               fresh=int(transfer),adoption=int(adopted),retained=int(retained),
               mechanism=verified*int(win and adopted and retained),
               passed=verified*int(all(marks.values()) and win and new and transfer)))
            for x in (base,fake):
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
            name="sourcebookr_"+key+"_%02d.csv"%(j//2048+1)
            report.output(name,rows[j:j+2048])
            assert (report.HERE/"metrics"/name).stat().st_size<940000
    print("SOURCEBOOKR",len(t["summary"]),len(t["histories"]),len(t["decisions"]))


if __name__=="__main__":
    emit()
