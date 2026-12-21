"""CODALENGTH. Openings and unchanged physical prefixes, without the private strings."""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import report
from codalength_run import target,setup,MODES,MODELS,ARMS,read,COUNTS,sig,digest
from coda_scores import ROOT,load
from coda_fit import location


def actual(desk,panel,j,entry):
    item=desk/panel
    if not (item/("first%02d.json"%j)).exists():
        return dict(matches=0,sent=0,matched=0,logged="")
    result=load(item,"first%02d"%j,read(desk/"settings.json"))
    data,spoken,key=result
    row=data["entries"]["write"]
    assert row["first"]==entry["initial"]["route"]
    sent=int(bool(row["submitted"] and row["opened"]==0))
    same=entry["reads"]["same"]
    matched=int(sent and sig(spoken["write"])==same["text"])
    if sent:
        assert matched and data["correct"]==same["exact"]
    return dict(matches=1,sent=sent,matched=matched,logged=key)


def grade(entries):
    n=len(entries)
    results={}
    for mode in MODES:
        total={k:sum(x["reads"][mode][k] for x in entries)
               for k in ("exact","name","phrase","ready","stop","target_signs")}
        score=total["exact"]
        diff=[a["reads"][mode]["exact"]-a["reads"]["same"]["exact"] for a in entries]
        assert score-sum(diff)==sum(x["reads"]["same"]["exact"] for x in entries)
        results[mode]=dict(n=n,**total,gained=diff.count(1),lost=diff.count(-1),change=sum(diff),
             write=sum(x["initial"]["route"]==0 for x in entries),
             inferred=sum(x["initial"]["correct_boundary"] for x in entries),
             raw=sum(x["initial"]["raw_name"] for x in entries))
    return results


def emit():
    t=defaultdict(list)
    for a in MODELS:
        for i in (1,2,3):
            h=location(ROOT,a,i)
            for arm in ARMS:
                src=target(ROOT,a,i)/(arm+".json")
                if not src.exists():
                    continue
                blob=read(src)
                previous=read(h/"settings.json")
                trained=read(h/arm/"result.json")
                assert blob["setup"]==setup(a,i,arm,previous,trained)
                assert digest(h/arm/"parameters.f32")==trained["trained"]
                tag=dict(arm=a,seed=i,lesson=arm)
                t["checks"].append(dict(**tag,settings=sig(blob["setup"]),source=digest(src),
                                 model=trained["trained"],seconds=blob["seconds"]))
                panels={}
                for panel,n in COUNTS.items():
                    entries=blob["panels"][panel]
                    assert len(entries)==n
                    matched=0
                    for j,e in enumerate(entries):
                        assert e["case"]==j and set(e["reads"])==set(MODES)
                        state=e["initial"]
                        assert state["length"]==(3 if panel=="held" else 4)
                        assert e["reads"]["stop"]==e["reads"]["later" if state["boundary"]==4 else "same"]
                        mark=actual(h/arm/"desk",panel,j,e)
                        matched+=mark["matches"]
                        row=dict(**tag,panel=panel,case=j)
                        t["cases"].append(dict(**row,**state,**mark))
                        for k in MODES:
                            t["reads"].append(dict(**row,mode=k,**e["reads"][k]))
                    grades=grade(entries)
                    panels[panel]=grades
                    t["panels"].extend(dict(**tag,panel=panel,mode=k,matched=matched,**v)
                                       for k,v in grades.items())
                first,later=panels["held"],panels["length"]
                ok=int(later["stop"]["change"]>=6 and first["stop"]["lost"]<=2)
                predicted=int(later["later"]["change"]>=6 and later["early"]["change"]<=2 and
                    later["stop"]["inferred"]>=9 and first["later"]["lost"]>=3)
                t["decisions"].append(dict(**tag,held=first["same"]["exact"],length=later["same"]["exact"],
                       change=later["stop"]["change"],lost=first["stop"]["lost"],
                       held_ready=first["stop"]["ready"],long_ready=later["stop"]["ready"],
                       forecast=predicted,diagnostic=ok))
    print("CODALENGTH",len(t["decisions"]),len(t["cases"]),sum(r["matched"] for r in t["cases"]))
    for key,data in t.items():
        report.output("codalength_"+key+".csv",data)


if __name__=="__main__":
    emit()
