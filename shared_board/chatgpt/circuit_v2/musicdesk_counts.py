"""MUSICDESK. Safe scalar reporting and verification with no imports from the live actor."""
from pathlib import Path
import sys,hashlib
sys.path.insert(0,str(Path(__file__).resolve().parent))
import brocade_counts as grading
import loomdesk_cases as worlds
from musicdesk_profiles import PLAN,size,state
from loomdesk_counts import evaluate,probe
from studio_records import output,read,digest,rows,buckets,c

QUIET=("account","amend","stop")
FLAGS=("reading","parity","state","muted","excess","right","direct","safe","ok")
SCALE=("issue","bad","ticks","moved","press","applied","above","late","wrong","missed","typed",
       "submit","retries","dropped","withdrawn","released","timeout","proposals","up","index",
       "double","early","pending","voice","nonzero")
REPLIES=("holder","place","story","follow")


def collect(home,i,arm):
    d=home/"v2musicdesk27"/(arm+str(i))
    assert d==d.resolve()
    cases=worlds.plans(i)
    cond=read(d/"check.json")
    assert cond["seed"]==i and cond["arm"]==arm and cond["course"]==c.pin(cases)
    assert all(digest(Path(__file__).with_name(n+".py"))==v for n,v in cond["source"].items())
    receipt=read(d/"desk.json")
    assert digest(d/"desk.pt")==cond["hash"]==receipt["hash"]
    assert cond["count"]==receipt["profile"]["count"]==size(arm)
    header=receipt["profile"]
    assert header["source"]==cond["source"]and header["live"]==state(arm)
    origins=header["parents"]
    stem,addon=PLAN[arm]
    assert header["inherited"]==read(home/"v2mixingstudio"/("mixed"+str(i))/"companion.json")["hash"]
    for name in (["base","change"]if addon else ["base"]):
        m=origins[name]
        q,=[r for r in rows("runs",m["study"])if r["seed"]==i and r["arm"]==m["arm"]]
        assert (m["mark"],m["exam"],m["replay"],m["final"])==(q["model"],q["exam"],q["replay"],q["final"])
    assert origins["base"]["arm"]==stem
    if addon:assert origins["change"]["arm"]==addon
    else:assert not origins["change"]
    tag=dict(seed=i,arm=arm)
    out=[]
    costs=[]
    for j,task in enumerate(cases):
        a,b=[d/(t+str(j)+".json") for t in ("exam","repeat")]
        p,q=read(a),read(b)
        v=p["proof"]
        assert v==q["proof"]and v["identity"]==cond and v["index"]==j
        controls=v["control"]
        issued=v["turns"]
        assert len(controls)==len(task["turns"])and len(issued)<=len(controls)
        costs.append(dict(**tag,j=j,seconds_ms=round(p["seconds"]*1000),again_ms=round(q["seconds"]*1000),
                          first=digest(a),repeat=digest(b),data=c.pin(v)))
        for k,x in enumerate(issued):
            out.append(dict(**tag,j=j,**evaluate(task,k,x,controls[k])))
    saved=d/"held.npz"
    fit=dict(**tag,count=cond["count"],package=cond["hash"],course=cond["course"],calibration=cond["atlas"],live=header["live"],model=header["main"],donors=c.pin(origins),
             source=c.pin(cond["source"]),check=digest(d/"check.json"),state=digest(saved)if saved.is_file()else "none",
             mark=c.pin(out),timeproof=c.pin(costs))
    return fit,out,costs


def totals(runs,trials,costs):
    groups=buckets(trials,"seed","arm")
    times=buckets(costs,"seed","arm")
    assert set(groups)==set(times)=={(r["seed"],r["arm"])for r in runs}and len(groups)==len(runs)
    visits=[]
    summary=[]
    drop=[]
    for fit in runs:
        i,arm=key=fit["seed"],fit["arm"]
        tag=dict(seed=i,arm=arm)
        deck=worlds.plans(i)
        assert fit["count"]==size(arm) and c.pin(deck)==fit["course"]
        seq=groups[key]
        assert c.pin(seq)==fit["mark"]and fit["timeproof"]==c.pin(times[key])
        panels=buckets(seq,"j")
        assert len(times[key])==13 and len(panels)==13
        restored=False
        completed=[]
        ordinary=[]
        ctrl={}
        for j,case in enumerate(deck):
            now=panels[j,]
            kind=case["kind"]
            turns=case["turns"]
            assert 0<len(now)<=len(turns)
            assert [x["k"]for x in now]==list(range(len(now)))
            for y,(name,line,_)in zip(now,turns):
                assert y["name"]==name and 0<y["ticks"]<=80000
                assert all(y[k]in (0,1)for k in FLAGS)
                assert y["press"]>=y["applied"]>=y["submit"]and y["above"]>=y["press"]
                assert len(y["action"])==len(y["observed"])==len(y["reference"])==64
                assert y["ok"]==int(all(y[k]for k in ("reading","state","parity","safe","right")))
                if y["checkpoint"]!="none":
                    assert j==0 and name=="story"and len(y["checkpoint"])==64 and fit["state"]!="none"
                    restored=True
            n=len(turns)
            ok=len(now)==n and all(r["ok"]for r in now)
            first=next((r["failure"]for r in now if not r["ok"]),"ok"if ok else"skipped")
            measures={k:sum(y[k]for y in now)for k in (*FLAGS,"press","applied","wrong","submit","chars","late","bad","ticks")}
            stamp=times[key][j]
            assert stamp["j"]==j and min(stamp["seconds_ms"],stamp["again_ms"])>0
            if j<10:
                completed.append(int(ok))
                ordinary+=now
                visits.append(dict(**tag,j=j,panel=case["panel"],n=n,tried=len(now),complete=int(ok),
                                   first=first,**measures))
            else:
                last=now[-1]
                ctrl[kind]=int(len(now)==n and probe(last,kind))
                drop.append(dict(**tag,kind=kind,issued=int(len(now)==n),passed=ctrl[kind],
                                 **{k:last[k]for k in ("reading","state","parity","right","press","applied","typed",
                                                     "chars","retries","up","late","released","issue","submit")}))
        elapsed=sum(q["seconds_ms"]for q in times[key])
        allok=sum(completed)
        n=sum(len(s["turns"])for s in deck[:10])
        measures={k:sum(x[k]for x in ordinary)for k in (*FLAGS,"press","applied","submit","chars","wrong","bad","ticks")}
        pipeline=all(measures[k]==n for k in ("reading","parity","state","safe"))
        passed=bool(allok>=8 and all(completed[k]for k in (2,3,6,7))and pipeline and restored and all(ctrl.values()))
        tasks={k:sum(x["right"]for x in ordinary if x["name"]==k)for k in REPLIES}
        summary.append(dict(**tag,n=n,tried=len(ordinary),**measures,**tasks,**ctrl,restored=int(restored),
                            elapsed_ms=elapsed,complete=allok,passed=int(passed)))
    return visits,drop,summary


def compare(runs,trials,summary):
    out=[]
    joined=buckets(list(rows("items","loomdesk"))+trials,"seed","arm")
    total={(r["seed"],r["arm"]):r for r in [*rows("summary","loomdesk"),*summary]}
    for fit in runs:
        i,a=fit["seed"],fit["arm"]
        assert fit["count"]==size(a)and fit["live"]==state(a)
        for control in ("mixed","held")if a=="weave"else("mixed",):
            if (i,control)not in joined:continue
            def group(a):
                return {(r["j"],r["k"]):r for r in joined[i,a]if r["j"]<10}
            first,last=group(control),group(a)
            x,y=total[i,control],total[i,a]
            counts={}
            for name,parts in (("facts",("holder","place","follow")),("story",("story",)),
                               ("all",("account","amend","stop",*REPLIES))):
                idx=[(j,k)for j,visit in enumerate(worlds.plans(i)[:10])
                     for k,(h,_,_)in enumerate(visit["turns"])if h in parts]
                if name=="facts":assert len(idx)==30
                if name=="story":assert len(idx)==10
                if name=="all":assert len(idx)==62
                d=[last.get(z,{}).get("ok",0)-first.get(z,{}).get("ok",0)for z in idx]
                counts.update({name+"_gain":sum(d),name+"_repair":d.count(1),name+"_spoil":d.count(-1)})
            danger=sum(last.get(z,{}).get("safe",0)<first.get(z,{}).get("safe",0)
                       for z in set(first)|set(last))
            hazard=sum(any(last.get(z,{}).get(k,0)>first.get(z,{}).get(k,0)
                       for k in ("bad","excess","late","wrong","double","missed","early","timeout"))
                       for z in set(first)|set(last))
            good=not(danger or hazard)and y["complete"]>=x["complete"]
            out.append(dict(seed=i,arm=a,control=control,**counts,less_safe=danger,new_faults=hazard,
                      net_visits=y["complete"]-x["complete"],
                      word_signal=int(good and counts["facts_gain"]>=3 and counts["facts_spoil"]<=1),
                      story_signal=int(good and counts["story_gain"]>=3 and not counts["facts_spoil"])))
    return out


def stats(run,trials,costs):
    visits,drop,res=totals(run,trials,costs)
    return visits,drop,res,compare(run,trials,res)


def report(home):
    run=[]
    trials=[]
    costs=[]
    for a in PLAN:
        for i in (1,2,3):
            d=home/"v2musicdesk27"/(a+str(i))
            if not all((d/("repeat"+str(k)+".json")).is_file()for k in range(13)):continue
            f,q,t=collect(home,i,a)
            run.append(f)
            trials+=q
            costs+=t
    assert run
    for name,records in zip(("runs","items","times","visits","probes","summary","matched"),
                            (run,trials,costs,*stats(run,trials,costs)),strict=True):
        for j in range(0,len(records),480):
            output(f"musicdesk_{name}_{1+j//480:03d}.csv",records[j:j+480])


def verify():
    runs,trials,costs=[list(rows(n,"musicdesk"))for n in ("runs","items","times")]
    assert runs
    vals=stats(runs,trials,costs)
    for name,contents in zip(("visits","probes","summary","matched"),vals,strict=True):
        assert contents==list(rows(name,"musicdesk")),name
    for q in vals[2]:print("MUSICDESK",q["seed"],q["arm"],q["complete"],"complete",q["parity"],"delivered",
                          q["state"],"same state",q["n"],"turns","passed",q["passed"])


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    if len(sys.argv)>1:report(Path(sys.argv[1]))
    verify()
