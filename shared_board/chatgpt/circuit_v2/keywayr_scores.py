"""KEYWAYR. Retest the same trajectories and reconstruct final physical effects."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from keywayr_run import ARMS,SETS,designs
from keyway_run import digest
from keyway_scores import verify_submission,evaluate


def count(rows,labels):
    return sum(r["success"] for r in rows if r["label"] in labels)


def compare(arms,edition):
    joint=arms["joint"]
    core=[r for r in joint if r["index"]<48]
    live=[r for r in joint if r["index"]<80]
    assert len(core)==48 and len(live)==80
    counts={}
    for name,tags,n in (("type",("font2","font3"),16),("delay",("beyond",),8),("miss",("drop","combined"),16)):
        for arm,values in arms.items():
            assert sum(t["label"] in tags for t in values)==n
            counts[arm+"_"+name]=count(values,tags)
    shape=counts["joint_type"]-counts["horizon_type"]
    delay=counts["joint_delay"]-counts["shape_delay"]
    core_score=sum(r["success"] for r in core)
    withdraw=count(live,("withdraw",))
    violations=sum(sum(d[k] for k in ("post","post_moves","wrong_field","premature","held","pending")) for d in live)
    refused=sum(d["terminal"] for d in live)
    good=core_score>=46 and withdraw==8 and counts["joint_type"]>=14 and counts["joint_delay"]==8
    gain=shape>=.10*16 and delay>=.10*8
    return dict(**counts,core=core_score,withdraw=withdraw,violations=violations,refused=refused,
                font_gain=100*shape/16,late_gain=100*delay/8,qualification=good,benefit=gain,
                passed=good and not violations and not refused and gain,
                long80=count(joint,("longer",)) if edition=="new" else "",
                mismatch=count(joint,("mixed",)) if edition=="new" else "")


def emit():
    out={k:[] for k in ("jobs","visits","totals","gates")}
    stimuli={}
    for family in ("rc","gru"):
        for seed in (1,2,3):
            for edition in SETS:
                by={}
                tags=dict(kind=family,seed=seed,edition=edition)
                for mode,(shapes,horizon) in ARMS.items():
                    parent=mode=="prior" and edition=="old"
                    file=("v2keywaylive" if parent else "v2keywayr"+edition+mode)
                    folder=Path(file+family+str(seed))
                    if not (report.DATA/folder/"score.json").exists():
                        continue
                    doc=report.read(folder/"score.json")
                    cfg=doc["config"]
                    rows=doc["results"]
                    assert cfg==report.read(folder/"settings.json")
                    assert cfg["seed"]==seed and cfg["kind"]==family and cfg["recipe"]==SETS[edition]
                    assert cfg["motor"]==report.read("v2porthole"+family+str(seed)+"/fit.json")["weights"]
                    if not parent:
                        assert cfg["edition"]==edition and cfg["arm"]==mode
                        assert cfg["shapes"]==shapes and cfg["horizon"]==horizon
                        assert rows==report.read(folder/"events.jsonl",True)
                        bank=list(designs(mode,edition))
                        assert digest((report.DATA/folder/"tape.npz").read_bytes())==doc["actions"]
                        check=[r.copy() for r in rows]
                        verify_submission(report.DATA,folder,doc,check,bank)
                        assert check==rows
                        for x,y in zip(rows,bank,strict=True):
                            assert x["index"]==y["index"] and x["goal"]==digest(y["phrase"].encode())
                            assert x["delay"]==y["delay"] and x["label"]==y["label"]
                            assert x["after"]==(32 if x["accepted"] else 0)
                            assert x["exact"]==int(x["tallied"] and x["goal"]==x["submitted"])
                            safe=not any(x[k] for k in ("post","post_moves","pending","held","wrong_field","premature"))
                            assert x["success"]==int(safe and (x["accepted"]>0 if y["cancel"] else x["exact"]))
                        out["jobs"].append(dict(**cfg,seconds=doc["elapsed"],actions=doc["actions"]))
                        out["visits"].extend(dict(**tags,arm=mode,**r) for r in rows)
                        out["totals"].extend(evaluate(rows,dict(**tags,arm=mode)))
                    for row in rows:
                        assert stimuli.setdefault((edition,row["index"]),row["input"])==row["input"]
                    by[mode]=rows
                if len(by)==4:
                    out["gates"].append(dict(**tags,**compare(by,edition)))
    for key,rows in out.items():
        if key=="visits" and rows:
            assert all(r["kind"] in ("rc","gru") for r in rows)
            for kind,suffix in (("rc",""),("gru","_gru")):
                subset=[r for r in rows if r["kind"]==kind]
                if subset:
                    report.output("keywayr_visits"+suffix+".csv",subset)
        elif rows:
            report.output("keywayr_"+key+".csv",rows)
    print("KEYWAYR",len(out["jobs"]),"experiments",len(out["visits"]),"tests",len(out["gates"]),"comparisons")


if __name__=="__main__":
    emit()
