"""Verify basis weights, labels and reversed execution before reporting MANDATE."""
from pathlib import Path
import sys
from collections import defaultdict
from math import isfinite
sys.path.insert(0,str(Path(__file__).resolve().parent))
from storymark_scores import report,H,w,hashed,code
import mandate_run as task
from mandate_totals import judge,ARMS,ROUTES


def case(f,j,y,q,slot):
    # Identify the final authoritative phrase by string location for diagnosis only.
    if f in ("negative","flip"):
        matches=[k for k,x in enumerate(task.cases.CHECK[y])if x in q]
        assert len(matches)==1
        form=matches[0]
    elif f in ("original","extra"):
        form=j%8
    else:form=-1
    return dict(panel=f,pair=j,want=y,slot=slot,hash=code(q),form=form,
         tail=(j//3)%2 if f=="flip" else -1)


def inspect(t,i,p,first,again,runner=task,arms=ARMS):
    proof=first["proof"]
    assert proof==again["proof"]and proof["seed"]==i and proof["files"]==runner.files()
    items,held=runner.cases.locked(i)
    assert code(items)==proof["course"] and code(held)==proof["test"]==runner.LOCK
    assert proof["steps"]==runner.STEPS and proof["batch"]==runner.BATCH
    opt=proof["checked"]
    assert (opt["pairs"],opt["flat_same"],opt["final_same"],opt["ordered_same"])==(384,384,192,0)
    keyed=[case(*z)for z in held]
    for a in arms:
        info=proof["runs"][a]
        path=p/(a+"_test.json")
        z=report.read(path)
        assert hashed(path)==info["report"]and info["after"]==w.digest(H/p/(a+".f32"))
        assert len(z["loss"])==runner.STEPS
        records=z["predictions"]
        assert set(records)==set(ROUTES)
        for step,(n,loss,grad)in enumerate(z["loss"],1):
            assert n==step and isfinite(loss) and isfinite(grad)
            t["steps"].append(dict(seed=i,arm=a,step=step,loss=loss,gradient=grad))
        t["fits"].append(dict(seed=i,arm=a,**info,fit=hashed(p/"fit.json"),repeat=hashed(p/"repeat.json"),
           seconds=first["times"][a],recheck=again["times"][a],source=code(proof["files"]),
           overlap=len(proof["overlap"]),**{k:v for k,v in proof.items() if k not in
                   ("seed","files","overlap","runs","checked")},**{k:v for k,v in opt.items()if k!="lengths"},
           **{path+"_hash":r["logits"]for path,r in records.items()}))
        for k,z0 in enumerate(keyed):
            r=dict(seed=i,arm=a,idx=k,**z0,seen=int(k in proof["overlap"]),clauses=opt["lengths"][k])
            for route in ROUTES:
                rec=records[route]
                assert len(rec["chosen"])==len(rec["prob"])==2984
                r[route]=rec["chosen"][k]
                scores=rec["prob"][k]
                assert all(0<=x<=1 for x in scores) and abs(sum(scores)-1)<1e-6
                assert scores[r[route]]==max(scores)
                for key,s in zip(("hold","text","draw"),scores,strict=True):r[route+"_"+key]=s
            t["trials"].append(r)
    judge(t,i,arms)


def results():
    t=defaultdict(list)
    for i in (1,2,3):
        p=task.site(Path("."),i)
        if (H/p/"repeat.json").exists():
            inspect(t,i,p,report.read(p/"fit.json"),report.read(p/"repeat.json"))
    return t


def emit(tab=None,prefix="mandate"):
    t=results()if tab is None else tab
    for k,rows in t.items():
        for j in range(0,len(rows),900):
            report.output("%s_%s_%02d.csv"%(prefix,k,j//900+1),rows[j:j+900])
    print(prefix.upper(),{k:len(rows)for k,rows in t.items()})


if __name__=="__main__":emit()
