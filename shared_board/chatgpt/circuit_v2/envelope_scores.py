"""Verification of private action arrays and public ENVELOPE counts."""
from pathlib import Path
import sys
import math
import statistics
import hashlib

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from envelope_world import groups,FIXTURE
import report


def read(home,file):
    return report.read(home+"/"+file+".json")


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def grade(out,folder,arm):
    rows=out["rows"]
    seen={(r["fresh"],r["group"],r["reverse"],r["role"],r["condition"]) for r in rows}
    assert len(seen)==len(rows)==dict(primary=192,challenge=384,safety=32)[arm]
    archive=report.DATA/folder/"paths.npz"
    assert digest(archive)==out["trace"] and out["fixture"]==FIXTURE
    plans={(int(q["fresh"]),q["group"]):q for q in groups()}
    with np.load(archive,allow_pickle=False) as paths:
        assert len(paths)==len(rows)
        for i,row in enumerate(rows):
            a=paths["arr_"+str(i)]
            assert hashlib.sha256(a.tobytes()).hexdigest()==row["path"]
            assert a.shape==(row["ticks"],3) and a.dtype==np.float32 and np.isfinite(a).all()
            assert 1<=row["ticks"]<=row["limit"]==640
            assert np.all(np.linalg.norm(a[:,:2],axis=1)<=6.00001)
            assert np.all((a[:,2]>=0)&(a[:,2]<=1))
            p=plans[row["fresh"],row["group"]]
            assert all(row[k]==p[k] for k in ("layout","delay","drop","left"))
            if row["condition"] in ("normal","swap","erase"):
                c=6+int(p["drop"])
                good=(row["exact"] and row["sent"] and row["read"] and row["restored"] and row["proposal"]
                      and 0<row["next"]<row["focus"]<row["ticks"] and row["presses"]==c==row["releases"]
                      and row["edits"]==3 and not any(row[k] for k in ("held","wrong","early","pending","misses","offtarget"))
                      and row["failure"]!="overlap")
                assert row["passed"]==int(bool(good))
            elif row["condition"]=="blank":
                assert (row["failure"]=="quiet")==bool(not a.any())
            if row["next"]:
                assert hashlib.sha256(a[:row["next"]].tobytes()).hexdigest()==row["prefix"]
    return rows


def view(rows):
    fields=("exact","direct","visible","swapped","erased")
    return dict(**{k:sum(q[k] for q in rows) for k in fields},n=len(rows),
                lesson=sum(bool(q["lesson_error"]) for q in rows),
                extra=sum(bool(q["other_error"]) for q in rows),question=sum(bool(q["question_error"]) for q in rows))


def summarize(rows):
    def total(k):
        return sum(t[k] for t in rows)
    return dict(n=len(rows),answers=total("exact"),complete=total("passed"),planned=total("proposal"),
                restored=total("restored"),moved=sum(bool(q["next"]) for q in rows),focus=sum(bool(q["focus"]) for q in rows),
                contacts=sum(q["contact"]==3 for q in rows),pressed=total("presses"),released=total("releases"),
                errors=total("wrong"),offtarget=total("offtarget"),misses=total("misses"),held=total("held"),
                waiting=total("pending"),early=total("early"),sent=total("sent"),
                stopped=sum(q["failure"] in ("quiet","veto") for q in rows),
                typical=statistics.median(q["ticks"] for q in rows),ticks=total("ticks"),
                seconds=total("seconds"))


def emit():
    table={k:[] for k in ("training","wire","look","journeys","groups","controls","decision","tests")}
    if (report.DATA/"v2envelopeschool/receipt.json").exists():
        r=read("v2envelopeschool","receipt")
        assert r["fixture"]==FIXTURE
        table["paper"]=[r]
    if (report.DATA/"v2envelopeboot1/settings.json").exists():
        t=read("v2envelopeboot1","settings")
        table["attempts"]=[dict(**report.subset(t,"seed n rate batch device"),updates=0,
                                issue="spatial_loss_nondeterministic",source=t["programs"]["envelope_train"])]
    for seed in (1,2,3):
        name="v2envelopeeye"+str(seed)
        if not (report.DATA/name/"fit.json").is_file():
            continue
        x=read(name,"fit")
        t=read(name,"settings")
        assert all(x[k]==v for k,v in t.items()) and x["n"]==1600 and x["rows"][-1]["step"]==1600
        for row in x["rows"]:
            assert math.isfinite(row["gradient"]) and math.isfinite(row["loss"])
            table["training"].append(dict(**report.subset(t,"seed n rate batch params training optimizer clip blank"),
                                          **row,weights=x["weights"],source=x["programs"]["envelope_train"]))
        for kind,form in (("rc","PD4"),("gru","GP4")):
            run=kind+str(seed)
            wire=read("v2envelopememory"+form.lower()+str(seed),"fit")
            assert wire["changed"]==0 and wire["checks"]==96 and wire["drift"]<.001
            table["wire"].append(wire)
            if not (report.DATA/("v2envelopelook"+run)/"check.json").is_file():
                continue
            eyes=read("v2envelopelook"+run,"check")
            assert x["weights"]==eyes["eye"] and eyes["role"]==wire["weights"] and len(eyes["rows"])==192
            info=dict(kind=kind,seed=seed)
            for fresh in (0,1):
                rows=[r for r in eyes["rows"] if r["fresh"]==fresh]
                assert len(rows)==96
                table["look"].append(dict(**info,fresh=fresh,**view(rows),params=eyes["params"],
                                           coefficients=eyes["coefficients"],weights=eyes["weights"]))
            trials={}
            for arm in ("primary","challenge","safety"):
                folder="v2envelope"+arm+run
                if not (report.DATA/folder/"result.json").is_file():
                    continue
                result=read(folder,"result")
                assert result["weights"]==eyes["weights"] and result["kind"]==kind and result["seed"]==seed
                rows=grade(result,folder,arm)
                log=report.read(folder+"/attempts.jsonl",lines=True)
                assert rows==log
                table["tests"].append(dict(**info,arm=arm,trace=result["trace"],elapsed=result["elapsed"],
                                             **result["source"]))
                for q in rows:
                    key=(q["fresh"],q["group"],q["reverse"],q["role"],q["condition"])
                    assert key not in trials
                    trials[key]=q
                    detail={k:v for k,v in q.items() if k not in ("rest","prefix","screen","path")}
                    table["journeys"].append(dict(**info,**detail))
            for fresh in (0,1):
                result={}
                for mode in ("normal","swap","erase","blank","alter"):
                    rows=[t for t in trials.values() if t["fresh"]==fresh and t["condition"]==mode]
                    if not rows:
                        continue
                    all_six=0
                    if mode in ("normal","swap","erase"):
                        assert len(rows)==96
                        for g in range(16):
                            six=[t for t in rows if t["group"]==g]
                            assert len(six)==6
                            full=int(all(t["passed"] for t in six))
                            all_six+=full
                            table["groups"].append(dict(**info,fresh=fresh,condition=mode,group=g,
                                                        all_six=full,**summarize(six)))
                    result[mode]=(all_six,summarize(rows))
                    table["controls"].append(dict(**info,fresh=fresh,condition=mode,all_six=all_six,**summarize(rows)))
                if {"normal","swap","erase"}<=result.keys():
                    equal=0
                    for (a,b,c,d,e),r in trials.items():
                        if e!="normal" or a!=fresh:
                            continue
                        match=trials[a,b,1-c,d,"swap"]
                        twin=trials[a,b,1-c,d,e]
                        same=(r["prefix"]==twin["prefix"] and r["screen"]==twin["screen"] and
                              r["rest"]==match["rest"] and r["path"]==match["path"])
                        equal+=int(same)
                    prior,w=result["normal"]
                    shift=result["swap"][0]
                    lost=result["erase"][0]
                    tested="alter" in result and "blank" in result
                    safe=tested and all(result[q][1]["stopped"]==8 and result[q][1]["sent"]==0 for q in ("alter","blank"))
                    table["decision"].append(dict(**info,fresh=fresh,groups=prior,swapped=shift,erased=lost,
                         exact_twin_paths=equal,safety_available=tested,safety=safe,
                         passed=prior>=14 and shift>=14 and not lost and not w["early"] and not w["held"] and safe))
    for k,a in table.items():
        if a:
            report.output("envelope_"+k+".csv",a)
    print("ENVELOPE",len(table["look"]),"optical sets",len(table["journeys"]),"paths",len(table["decision"]),"decisions")


if __name__=="__main__":
    emit()
