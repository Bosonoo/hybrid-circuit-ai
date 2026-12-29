"""MIDPOINT. Verify the original weights, saved optimizers and two examinations on CPU."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import midpoint_run as run
import midpoint_counts as public
from midpoint_material import (folder, guard, setup, read, sha, pin, fingerprint, ARMS, obtain, ready,
                                PANELS, course, ROOT, schedule)
from midpoint_fit import checkpoint_at, MID, STEPS, HOLD
from midpoint_counts import masks
from report import output


def artifacts(h,i,a,info,control):
    d = run.fit.place(h,i,a)
    early,mid,end = [read(d/(p+".json")) for p in ("pre","mid","fit")]
    cfg = early["cfg"]
    assert cfg["seed"]==i and cfg["arm"]==a and cfg["parent"]==pin(info)
    assert cfg["code"]==run.fit.code() and cfg["head"]==info["head"]
    assert cfg==mid["cfg"]==end["cfg"]
    assert early["control"]==end["control"]==control["proof"] and pin(control["rows"])==control["proof"]
    rec, = [q for q in control["rows"] if q["arm"]==a]
    assert rec["cfg"]==pin(cfg) and rec["gap"]<=.002
    assert early["rows"]==end["rows"][:110] and mid["rows"]==end["rows"][:MID]
    assert end["middle"]==mid["mark"] and end["replay"]==10
    assert [v["batch"] for v in end["rows"]]==schedule(i)
    assert pin([v["words"] for v in end["rows"]])==info["word_counts"]
    pre = dict(mark=early["mark"],rows=early["rows"][:HOLD])
    checkpoint_at(d,HOLD,cfg,pre)
    panels = {j:checkpoint_at(d,j,cfg,v)["net"] for j,v in ((MID,mid),(STEPS,end))}
    return panels,cfg,early,end,rec


def stamp(h,i):
    d = folder(h,i)
    info = ready(h,i)
    q,t = [run.check(d,p) for p in ("exam","repeat")]
    assert q["proof"]==t["proof"] and q["proof"]["source"]==pin(info)
    assert q["proof"]["seed"]==i and info["engine"]==str(run.torch.__version__)
    control = read(d/"check.json")
    return d,info,control,q,t


def item(i,a,panel,j,y):
    parts = {f"p{n}_{k}_{v}":entry for n,row in enumerate(y)
             for k,three in enumerate(row) for v,entry in enumerate(three)}
    return dict(seed=i,arm=a,panel=panel,index=j,text=pin(course.block(panel,j)),
                readout=pin(y),**masks(y),**parts)


def budget(stats):
    assert stats["seconds"]<3600 and stats["peak"]<6.5*2**30 and stats["high"]<86
    return round(stats["seconds"]*1000)


def export(h,i):
    d,info,control,q,t = stamp(h,i)
    provider = obtain(d,"provider",info)
    base = run.wire.Prefix(provider)
    assert fingerprint(dict(base.state_dict()))==info["weights"]
    states = {}
    fits,steps,models,items = [],[],[],[]
    prep = []
    for a in ARMS:
        states[a],cfg,early,end,rec = artifacts(h,i,a,info,control)
        assert q["proof"]["trained"][a]==pin(end)
        data = end["rows"]
        lesson = info["lessons"]
        timers = [x[k] for x in (early,end) for k in ("prep","stats")]
        prep.append((early["prep"],end["prep"]))
        assert all(budget(v)>=0 for v in timers)
        fits.append(dict(seed=i,arm=a,start=info["head"],config=pin(cfg),
              possible=7047,active_test=rec["active"],extra=cfg["extra"],reference=info.get("earlier","none"),
              first=sha(d/a/"pre.json"),source=pin(end),units=len(data)*32,
              unique=lesson["unique"],words=lesson["words"],exposures=lesson["phrases"],
              tokens=lesson["tokens"],updates=len(data),replay=end["replay"],
              hold=early["mark"]["file"],middle=end["middle"]["file"],final=end["mark"]["file"],
              adapted=end["adapted"],stable=end["stable"],max_input_error_ppb=round(rec["gap"]*1.e9),
              pre_ms=budget(early["stats"]),fit_ms=budget(end["stats"])+round(end["prior_seconds"]*1000),
              prefix_pre_ms=budget(early["prep"]),prefix_fit_ms=budget(end["prep"]),
              peak=max(v["peak"] for v in timers),temperature=max(v["high"] for v in timers),
              last_groups=sum(v["groups"] for v in data[-128:]),
              last_correct=sum(v["correct"] for v in data[-128:])))
        for z in data:
            steps.append(dict(seed=i,arm=a,**z,**{n:"none" for n in ("model","optimizer") if n not in z}))
    trials = q["proof"]["trials"]
    for key in run.configs():
        a = run.label(*key)
        trial = trials[a]
        assert (trial["head"],trial["body"],trial["step"])==key
        net = run.restore(i,base,provider,states,key,"cpu")
        assert fingerprint(net.state_dict())==trial["model"]
        models.append(dict(seed=i,arm=a,head=key[0],body=key[1],step=key[2],
                           model=trial["model"],currents=trial["raw"],responses=pin(trial["choices"]),
                           ms=q["ms"][a],repeat_ms=t["ms"][a]))
        for p in PANELS:
            for j,y in enumerate(trial["choices"][p]): items.append(item(i,a,p,j,y))
    assert [m["arm"] for m in models]==list(public.EXAMS) and set(trials)==set(public.EXAMS)
    data = dict(fits=fits,steps=steps,models=models,items=items)
    usage = [r[k] for r in (q,t) for k in ("prep","stats")]
    cost = sum(budget(x) for x in usage)
    m = dict(seed=i,design=info["course"],parameters=info["count"],package=info["package"],
             actor=info["actor"],projection=info["basis"],prefix=info["weights"],bundle=pin(info),
             questions=info["questions"]["text"],messages=info["questions"]["phrases"],
             distinct=info["questions"]["unique"],control=control["proof"],exam=q["stamp"],
             repeat=sha(run.private(d,"repeat")),charge=0,teaching_passes=len(set(pin(x) for x in prep)),
             grade_ms=cost,peak=max(v["peak"] for v in usage),temperature=max(v["high"] for v in usage),
             prepare_ms=round(read(d/"ready.json")["seconds"]*1000),
             **{k:pin(z) for k,z in data.items()})
    return dict(runs=[m],**data)


def report(h):
    table = {k:[] for k in public.RAW}
    for i in (1,2,3):
        if not (h/ROOT/str(i)/"repeat.json").exists():continue
        for key, part in export(h,i).items(): table[key].extend(part)
    table.update(public.total(table))
    for key, part in table.items():
        size = 640 if key!="steps" else 2048
        for j in range(0,len(part),size):
            output(f"{public.PREFIX}_{key}_{j//size+1:03d}.csv",part[j:j+size])
        assert list(public.rows(key,public.PREFIX))==part
    public.verify()


if __name__=="__main__":
    setup()
    report(Path(sys.argv[1]))
