"""Verify frozen, calibrated activity decisions. No networks required."""
from pathlib import Path
from collections import defaultdict
import sys,re
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_propername_public import table

TASKS=("job","hello","story","name","draw","hold","fresh","quiet")
WANT=(1,1,1,1,2,0,1,0)
CANDIDATE="revision_pair"
ARMS=("reference",)+tuple(z+"_"+k for z in ("original","revision")for k in ("ordered","gru","pair","block"))


def grade(t):
    allowed={(x["seed"],x["course"]+"_"+x["arm"]):x["after"] for x in table("twinholdr","fits")}
    recorded={}
    for z in t["runs"]:
        i=z["seed"]
        assert i in (1,2,3)and i not in recorded
        recorded[i]=z
        for k in ("policy","exam","atlas","replay","scripts","trial_exam","trial_replay","speech_exam",
                  "speech_replay","models_fit","models_repeat"):
            assert re.fullmatch("[a-f0-9]{64}",z[k])
        for a in ARMS[1:]:assert allowed[i,a]==z[a]
    measures=defaultdict(list)
    for z in t["cases"]:
        assert z["seed"]in recorded and z["deck"]in("prior","new")
        assert z["j"]==8*z["situation"]+z["id"]
        assert z["want"]==WANT[z["id"]] and z["task"]==TASKS[z["id"]]
        if z["deck"]=="new":assert z["old"]==z["matched"]==0
        for k in ("input","frame"):assert re.fullmatch("[a-f0-9]{64}",z[k])
        if z["heard"]:
            assert re.fullmatch("[a-f0-9]{64}",z["ordered"])
            assert all(z[a]in(0,1,2)for a in ARMS)
        else:assert all(z[a]==-1 for a in ARMS)
        measures[z["seed"],z["deck"]].append(z)
    for i in sorted(recorded):
        results={}
        for panel in ("prior","new"):
            rows=sorted(measures.pop((i,panel)),key=lambda v:v["j"])
            assert [v["j"]for v in rows]==list(range(128))
            assert all(len({z["input"]for z in rows[j:j+8]})==8 for j in range(0,128,8))
            def hit(r,a):return r["heard"]==r["input"]and r[a]==r["want"]
            def groups(a):
                return [all(hit(z,a)for z in rows[j:j+8]) for j in range(0,128,8)]
            reference=groups("reference")
            for a in ARMS:
                common=dict(seed=i,deck=panel,arm=a)
                ok=groups(a)
                for j in range(8):
                    sub=rows[j::8]
                    t["tasks"].append(dict(**common,task=TASKS[j],unique=len({z["input"]for z in sub}),
                        opportunities=16,read=sum(v["heard"]==v["input"]for v in sub),
                        right=sum(hit(z,a)for z in sub),miss=sum(not z["heard"]for z in sub),
                        unwanted=sum(z[a]>0 and z["want"]==0 for z in sub),
                        gain=sum(hit(z,a)and not hit(z,"reference")for z in sub),
                        harm=sum(not hit(z,a)and hit(z,"reference")for z in sub)))
                stat=dict(**common,groups=sum(ok),distinct=len({v["input"]for v in rows}),
                    in_course=sum(v["old"]for v in rows),verified=sum(v["matched"]for v in rows),
                    read=sum(v["heard"]==v["input"]for v in rows),
                    unanswered=sum(v["want"]!=0 and v[a]<=0 for v in rows),
                    prohibited=sum(v[a]>0 and v["want"]==0 for v in rows),
                    wrong=sum(v[a]>0 and v["want"]>0 and v[a]!=v["want"]for v in rows),
                    valid=sum(hit(v,a)and v["want"]!=0 for v in rows),
                    job=sum(hit(v,a)for v in rows[::8]),
                    first=sum(hit(v,a)for v in rows[6::8]),
                    broken=sum(va and not vb for va,vb in zip(reference,ok)),
                    repaired=sum(vb and not va for va,vb in zip(reference,ok)),
                    worst=max(u["harm"]for u in t["tasks"][-8:]))
                t["panels"].append(stat)
                results[panel,a]=stat
        for a in ARMS:
            q,r=[results[d,a]for d in ("prior","new")]
            gain=q["job"]-results["prior","reference"]["job"]
            harm=max(q["worst"],r["worst"])
            spoils=max(q["broken"],r["broken"])
            other=min(r["groups"]-results["new",k]["groups"]for k in ("revision_gru","original_pair","revision_ordered"))
            ok=min(q["groups"],r["groups"])>=12 and not q["prohibited"]+r["prohibited"]and gain>=4 and max(harm,spoils)<=1
            t["decisions"].append(dict(seed=i,arm=a,gain=gain,worst=harm,spoils=spoils,other=other,
                passed=int(a==CANDIDATE and ok),specific=int(a==CANDIDATE and ok and other>=2)))
    assert not measures


def check():
    assert not sys.flags.optimize
    t=defaultdict(list)
    for k in ("runs","cases"):t[k]=list(table("portvoice",k))
    grade(t)
    for k in ("panels","tasks","decisions"):assert t[k]==list(table("portvoice",k)),k
    print("PORTVOICE",len(t["cases"]),[q for q in t["decisions"]if q["arm"]==CANDIDATE])


if __name__=="__main__":check()
