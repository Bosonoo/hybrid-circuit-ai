"""STORYPORT. Read local and portable numerical runs, preserve every original test.

    python -I -B storyport_scores.py INPUTS TRIALS briar
    python -I -B storyport_scores.py INPUTS TRIALS tinker

The local BRIAR physical restart remains required. For a worker run use the
independent step-100 receipt, the pilot, the two matching tapes and the
returned float32 hash. Recovery for interrupted training on a released
worker requires refitting from the certified parent.
"""
from pathlib import Path
import hashlib,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from study_volumes import split
import study_yielding
from storyport_read import placement,p,suite
import report


def add_fit(t,i,a,fit,pre,snap,doc):
    plan=fit["spec"]
    ck=doc["whole"]
    u=pre["earlier"]
    tag=dict(seed=i,arm=a)
    t["fit"].append(dict(**tag,whole=ck,parameters=p.COUNT,first=1,last=1024,
       earlier=p.PARENTS[i-1],plan=plan["deck"]["receipt"],mask=plan["deck"]["e"],horizon=plan["horizon"],
       action=plan["action"],source=doc["files"]["fit.json"][1],start=doc["files"]["pre.json"][1],
       resume=snap["file"],restart=fit["restored"],peak=max(fit["peak"],pre["peak"]),
       max_temp=max(fit["maximum"],pre["maximum"]),seconds=pre["elapsed"]+fit["elapsed"],
       interval=sum(fit["durations"]),exposures=sum(plan["deck"]["sizes"]),
       changed_lower=fit["changes"]["earlier"],changed_upper=fit["changes"]["plain"],
       across=u["whole"]["norm"],request=u["whole"]["request"],cut=u["short"]["count"],
       reset=u["reset"]["count"],request_101=fit["earlier"]["whole"]["request"],
       whole_forward=u["whole"]["signal"],prefix=u["earlier"],script=p.stamp(plan["programs"])))
    for q,secs in zip(fit["history"],fit["durations"],strict=True):
        arr=q["source"]
        t["history"].append(dict(**tag,step=q["step"],rate=q["lr"],lower=q["lower"],
            first=arr[0],second=arr[1],short=arr[2],review=arr[3],norm=q["norm"],loss=q["loss"],
            digest=p.stamp(q),seconds=secs))
    return ck


def adapter(name,module,records):
    local=module.fitted
    def joined(home,t,i,a):
        folder=home/f"v2storyport{i}"/a
        if not (folder/"return.json").is_file():return local(home,t,i,a)
        f,doc=placement(home,i,a)
        assert folder==f.parent and name==suite(i,a)[0]
        assert doc==p.verify(folder,i,a)
        exam=home/f"v2{name}_eval{i}"/a/"exam.json"
        if exam.is_file():
            ref=module.w.read(exam)["proof"]["ref"]
            assert ref["transport"]==p.stamp(doc) and ref["lessons"]==p.approved.LESSONS[i-1]
        def read(k):
            key=k+".json"
            data=(folder/key).read_bytes()
            assert [len(data),hashlib.sha256(data).hexdigest()]==doc["files"][key]
            return p.safeobj(data,2**20)
        pilot,pre,snap,fit=map(read,("pilot","pre","step100","fit"))
        records.append(dict(seed=i,arm=a,steps=fit["end"],writer=doc["whole"],
            first=pre["start"]+1,pilot=pilot["end"],pilot_replay=pilot["history"]==fit["history"][:200],
            clock=pilot["seconds"],projected=pilot["projection"],pre=pre["elapsed"],fit=fit["elapsed"],
            peak=max(v["peak"]for v in (pre,pilot,fit)),temp=max(v["maximum"]for v in (pre,pilot,fit)),
            restore=fit["restored"],program=doc["trainer"],snapshot=snap["file"],delivery=p.stamp(doc),
            lessons=p.approved.LESSONS[i-1],supplement=p.approved.ZIP[i-1]))
        return add_fit(t,i,a,fit,pre,snap,doc)
    return joined


def emit(home,name):
    assert name in ("briar","tinker")
    if name=="briar":import briar_scores as module
    else:import tinker_scores as module
    rows=[]
    old=module.fitted
    try:
        module.fitted=adapter(name,module,rows)
        module.emit(home)
    finally:
        module.fitted=old
    if rows:report.output(f"storyport_{name}_001.csv",rows)
    print("STORYPORT",name,len(rows),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize and len(sys.argv)==4
    emit(split(Path(sys.argv[1]),study_yielding.Volume(sys.argv[2])),sys.argv[3])
