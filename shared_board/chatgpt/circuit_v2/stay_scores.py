"""Strict event and seed accounting for STAY."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import report

ENDS=(0,1,8,64,256,1024)
KINDS=("deny","imagine","mixed")


def case(r):
    assert r["n"]==128 and r["eligible"]==256*r["events"] and 0<=r["positive"]<=r["eligible"]
    assert 0<=r["exact_all"]<=r["exact_now"]<=128 and r["after"]<=r["changes"]<=128
    assert 0<=r["lost"]<=r["original"]<=512 and 0<=r["lost_after"]<=r["original"]
    assert r["before_delta"]>=0 and r["worst"]+1e-7>=r["before_delta"]
    if r["events"]==0:
        assert r["before"]==r["final"] and r["exact_all"]==128 and r["worst"]==0
    return min(r["all_six"],r["after"])>=.90*128 and max(r["lost"],r["lost_after"])<=.02*r["original"]


def grade(rows):
    assert len(rows)==36
    items={(r["condition"],r["threshold"],r["events"]):r for r in rows}
    decisions=[]
    for threshold in (0,1):
        cold=[items[k,threshold,0] for k in KINDS]
        assert len({(r["before"],r["logits"],r["post"]) for r in cold})==1
        for k in KINDS:
            seq=[items[k,threshold,t] for t in ENDS]
            assert len({r["before"] for r in seq})==1 and all(
                 b["exact_all"]<=a["exact_all"] and b["positive"]>=a["positive"] for a,b in zip(seq,seq[1:]))
            correct=[case(r) for r in seq]
            change=min(items[k,threshold,t][label]-items[k,0,t][label]
                       for t in (0,1) for label in ("all_six","after"))
            new=seq[-1]["all_six"]
            before=items[k,0,1024]["all_six"]
            decisions.append(dict(condition=k,threshold=threshold,min_initial_gain=change,long_gain=new-before,
                              retention=new,accepted=seq[-1]["after"],exact=seq[-1]["exact_all"],
                              passed=int(all(correct) and change>=-2.56),untouched=int(seq[-1]["exact_all"]==128)))
    return decisions


def emit():
    episodes=[]
    runs=[]
    marks=[]
    tests=[]
    for form in ("PD4","GP4"):
        for seed in (1,2,3):
            kw=dict(form=form,seed=seed)
            spec="v2stay"+form.lower()+str(seed)+"/score.json"
            if not (report.DATA/spec).exists():
                continue
            s=report.read(spec)
            assert s["band"]==.5 and s["limit"]==1024 and s["deck"]==376219
            assert all(s[k]==v for k,v in kw.items())
            assert s["origin"]==report.read("v2routetied"+form.lower()+str(seed)*2+"/results.json")["checkpoint"]
            runs.append({k:v for k,v in s.items() if k!="rows"})
            episodes.extend(dict(**kw,**row) for row in s["rows"])
            marks.extend(dict(**kw,**r) for r in grade(s["rows"]))
        for threshold in (0,1):
            subset=[r for r in marks if r["form"]==form and r["threshold"]==threshold]
            if len(subset)!=9:
                continue
            byseed=[sum(q["long_gain"] for q in subset if q["seed"]==i) for i in (1,2,3)]
            exact=all(r["untouched"] for r in subset)
            safe=all(r["passed"] for r in subset)
            gain=sum(byseed)/1152.
            tests.append(dict(form=form,threshold=threshold,all_answer=bool(safe),all_exact=bool(exact),
                         gain_1=byseed[0],gain_2=byseed[1],gain_3=byseed[2],total=1152,points=100*gain,
                         useful=bool(threshold and safe and gain>=.10 and min(byseed)>=0)))
    assert len({(r["inputs"],r["names"],r["stream"]) for r in runs})<=1
    for title,rows in (("jobs",runs),("rows",episodes),("gates",marks),("decision",tests)):
        if rows:
            report.output("stay_"+title+".csv",rows)
    print("STAY",len(runs),tests)


if __name__=="__main__":
    emit()
