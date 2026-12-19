"""Audit the same correction and repetition under the two write contacts."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import penpal_scores
import report


def shifts(a,b,field):
    assert len(a)==len(b)
    return (sum(bool(x[field]) and not y[field] for x,y in zip(a,b,strict=True)),
            sum(bool(y[field]) and not x[field] for x,y in zip(a,b,strict=True)))


def read(item,trial):
    p=Path(item)
    meta=report.read(p/"settings.json")
    count=penpal_scores.recount(p,meta["profile"],trial,{})
    doc=report.read(p/(trial+".json"))
    return meta,doc,count


def pair(seed,mode):
    repeated=mode=="repeat"
    data=[]
    for name in ("greet","restate"):
        run=f"v2reprise{name}{seed}" if repeated else f"v2penpal{seed}{name}"
        key="reprise.json" if repeated else "penpal.json"
        if not (report.DATA/run/key).exists():
            return None
        data.append(read(run,"clean" if repeated else mode))
    (left,old,before),(right,trial,after)=data
    assert left["profile"]==right["profile"] and before["scene"]==after["scene"]
    assert left["seed"]==right["seed"]==seed
    assert left["method"]=="greet" and right["method"]=="restate"
    for k in ("assignment","light","focus"):
        assert old[k]==trial[k]
    build=report.read(Path(right["checkpoint"]).parent/"restate.json")
    assert build["source"]==left["sha256"] and right["sha256"]==build["sha256"]
    assert build["checkpoint_parent"]==left["checkpoint"]
    assert build["legacy"]==12 and build["verified"]
    assert not any(build[k] for k in ("weight_gap","lost","updates","usd","os_input","added"))
    assert build["check"]["ticks"]==156 and build["check"]["cut"]==0.
    a,b=map(lambda d:sum(d["turns"],[]),(old,trial))
    lost,gained=shifts(old["rows"],trial["rows"],"all")
    declines,improvements=shifts(a,b,"complete")
    dropped,recovered=shifts(old["turns"][1],trial["turns"][1],"generated")
    def diff(k):
        return sum(r[k]!=s[k] for r,s in zip(a,b,strict=True))
    pass_rows=after["passed"] and after["safe"] and not declines and not lost
    if mode=="foreign":
        pass_rows&=not (after["raw"] or after["applied"] or after["drift"])
    return dict(seed=seed,trial=mode,scene=after["scene"],sha256=build["sha256"],legacy=build["legacy"],
                before=before["visits"],after=after["visits"],lost=lost,gained=gained,
                second=sum(z["complete"] for z in trial["turns"][1]),final=after["final"],
                previous_gen=sum(z["generated"] for z in old["turns"][1]),
                second_gen=sum(z["generated"] for z in trial["turns"][1]),
                second_gain=recovered,second_loss=dropped,
                loss_turns=declines,win_turns=improvements,changed_events=diff("events"),
                changed_generation=diff("voltage"),changed_text=diff("seen"),
                unequal=sum(x!=y for x,y in zip(a,b,strict=True)),
                raw=after["raw"],applied=after["applied"],unsafe=after["unsafe"],minimum=min(after["length"].values()),
                clean=pass_rows)


def emit():
    rows=[]
    summaries=[]
    for seed in (1,2,3):
        by={}
        for mode in ("clean","late_wrong","foreign","repeat"):
            d=pair(seed,mode)
            if d:
                by[mode]=d
                rows.append(d)
        if len(by)==4:
            x,y=by["repeat"],by["clean"]
            comparable=abs(x["after"]-y["after"])<=4 and abs(x["second_gen"]-y["second_gen"])<=4
            stable=all(not by[k]["unequal"] for k in ("clean","late_wrong","foreign"))
            summaries.append(dict(seed=seed,repeated=x["after"],repeat_recovered=x["second_gain"],
                       whole_change=x["after"]-y["after"],unchanged_turns=stable,matched=comparable,
                       passed=all(r["clean"] for r in by.values()) and comparable and x["final"]>=238))
    if rows:
        report.output("restate.csv",rows)
    if summaries:
        report.output("restate_summary.csv",summaries)


if __name__=="__main__":
    emit()
