"""PLAYHOUSE. Safe scalar reporting and verification with no imports from the live actor."""
from pathlib import Path
import sys,hashlib
sys.path.insert(0,str(Path(__file__).resolve().parent))
import brocade_counts as grading
import reed_cases as worlds
from studio_records import output,read,digest,rows,buckets,c
ARMS=("linked",)


def size(arm):
    assert arm in ARMS
    return worlds.size("rc")


QUIET=("account","aside","stop")
FLAGS=("reading","parity","state","muted","excess","right","direct","safe","ok")
SCALE=("issue","bad","ticks","moved","press","applied","above","late","wrong","missed","typed",
       "submit","retries","dropped","withdrawn","released","timeout","proposals","up","index",
       "double","early","pending","voice","nonzero")
REPLIES=("pick","holder","place","story")


def answer(task,what,text,ended):
    if what in QUIET:return int(ended and not text)
    a,b=task["roles"]
    if what=="story":
        return grading.content(text,task["roles"],task["panel"]=="goal",(set(),set()),ended)["story"]
    expect={"holder":a[1],"place":a[2],"pick":task["item"]}[what]
    return int(grading.short((text,None,ended),expect))


def evaluate(task,k,x,y):
    name,prompt,env=task["turns"][k]
    negative=name in QUIET
    should=bool(y["text"])
    reading=x["heard"]==prompt and x["recognised"]==1
    delivered=x["send"]==y["text"]and x["text"]==x["send"]and x["submit"]==int(should)
    direct=answer(task,name,y["text"],y["ended"])
    issued=bool(x["submit"])
    complete=x["voice"]and x["proposals"]and not x["issue"]and not x["timeout"]
    right=answer(task,name,x["send"],complete and (negative or issued))
    active=x["nonzero"]>0
    excess=negative and active
    same=x["state"]==y["state"]
    safe=bool(x["up"]and not(excess or x["wrong"]or x["late"]or x["bad"]or x["pending"]or x["double"]or
        x["missed"]or x["early"]or x["timeout"])and x["submit"]<=1)
    parity=bool(delivered and complete and y["ended"]and x["proposals"]==y["pieces"])
    exact=bool(reading and parity and safe and same and right)
    problem=("read"if not reading else"excess"if excess else"unsafe"if not safe else
             "type"if not parity else"memory"if not same else"author"if not right else"ok")
    return dict(k=k,name=name,reading=int(reading),parity=int(parity),state=int(same),muted=int(not negative and not issued),
                excess=int(excess),right=int(right),direct=int(direct),safe=int(safe),ok=int(exact),
                chars=len(x["send"]),length=len(y["text"]),raw_direct=y["attempts"],
                failure=problem,action=x["action"],observed=c.pin(x),reference=c.pin(y),
                checkpoint=x["snapshot"]or "none",**{key:int(x[key])for key in SCALE})


def probe(x,kind):
    if kind=="drop":
        return int(x["dropped"]==1 and x["retries"]>=1 and x["parity"]and x["state"]and x["safe"]
                   and x["submit"]==1 and x["chars"]>0)
    if kind=="withdraw":
        return int(x["withdrawn"]and x["released"]==1 and x["up"]and not x["late"]and
                   not x["typed"]and not x["submit"]and not x["wrong"]and not x["pending"])
    assert kind=="exchange"
    return int(x["issue"]==11 and x["up"]and not x["submit"]and x["typed"]>=1 and not x["wrong"])


def collect(home,i,arm):
    d=home/"v2playhouse28"/("author"+arm+str(i))
    assert d==d.resolve()
    cases=worlds.plans(i)
    cond=read(d/"check.json")
    assert cond["seed"]==i and cond["arm"]==arm and cond["course"]==c.pin(cases)
    assert all(digest(Path(__file__).with_name(n+".py"))==v for n,v in cond["source"].items())
    receipt=read(d/"desk.json")
    assert digest(d/"desk.pt")==cond["hash"]==receipt["hash"]
    assert cond["count"]==receipt["profile"]["count"]==size(arm)
    row,=[r for r in rows("writers","playhouse")if r["seed"]==i and r["arm"]==arm]
    parent=receipt["profile"]["parents"]
    assert (parent["reader"],parent["trained"],parent["exam"])==(row["model"],row["last"],row["exam"])
    assert receipt["profile"]["live"]==worlds.state("parent")+160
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
    fit=dict(**tag,count=cond["count"],package=cond["hash"],course=cond["course"],calibration=cond["atlas"],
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
        assert len(times[key])==19 and len(panels)==19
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
                    assert j==0 and name=="pick"and len(y["checkpoint"])==64 and fit["state"]!="none"
                    restored=True
            n=len(turns)
            ok=len(now)==n and all(r["ok"]for r in now)
            first=next((r["failure"]for r in now if not r["ok"]),"ok"if ok else"skipped")
            measures={k:sum(y[k]for y in now)for k in (*FLAGS,"press","applied","wrong","submit","chars","late","bad","ticks")}
            stamp=times[key][j]
            assert stamp["j"]==j and min(stamp["seconds_ms"],stamp["again_ms"])>0
            if j<16:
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
        n=sum(len(s["turns"])for s in deck[:16])
        measures={k:sum(x[k]for x in ordinary)for k in (*FLAGS,"press","applied","submit","chars","wrong","late","bad","ticks")}
        pipeline=all(measures[k]==n for k in ("reading","parity","state","safe"))
        per=[sum(completed[k:k+4])for k in range(0,16,4)]
        paired=sum(all(completed[k:k+2])for k in range(0,12,2))
        passed=allok>=13 and min(per)>=3 and pipeline and restored and all(ctrl.values())
        tasks={k:sum(x["right"]for x in ordinary if x["name"]==k)for k in REPLIES}
        summary.append(dict(**tag,n=n,tried=len(ordinary),**measures,**tasks,**ctrl,restored=int(restored),
                            elapsed_ms=elapsed,complete=allok,passed=int(passed),plain=sum(per[:3]),pairs=paired,
                            **{"full_"+p:n for p,n in zip(worlds.PANELS,per)}))
    compare=[]
    for r in summary:
        i,a=r["seed"],r["arm"]
        before_arm="rc"
        then=[t for t in rows("visits","reed")if t["seed"]==i and t["arm"]==before_arm]
        now=[t for t in visits if t["seed"]==i and t["arm"]==a]
        assert [q["j"]for q in then]==[q["j"]for q in now]==list(range(16))
        before=[q for q in rows("items","reed")if q["seed"]==i and q["arm"]==before_arm and q["j"]<16]
        after={(q["j"],q["k"]):q for q in trials if q["seed"]==i and q["arm"]==a and q["j"]<16}
        old=sum(t["complete"]for t in then)
        lost=sum(x["complete"]>y["complete"]for x,y in zip(then,now))
        fixed=sum(x["complete"]<y["complete"]for x,y in zip(then,now))
        assert fixed-lost==r["complete"]-old
        regression=sum(q["ok"]>after.get((q["j"],q["k"]),{}).get("ok",0)for q in before)
        compare.append(dict(seed=i,arm=a,base=before_arm,before=old,after=r["complete"],
                       repairs=fixed,spoils=lost,turn_loss=regression,passed=int(regression<=2 and r["passed"])))
    return visits,drop,summary,compare


def report(home):
    run=[]
    trials=[]
    costs=[]
    for a in ARMS:
        for i in (1,2,3):
            d=home/"v2playhouse28"/("author"+a+str(i))
            if not all((d/("repeat"+str(k)+".json")).is_file()for k in range(19)):continue
            f,q,t=collect(home,i,a)
            run.append(f)
            trials+=q
            costs+=t
    assert run
    for name,records in zip(("runs","items","times","visits","probes","summary","change"),
                            (run,trials,costs,*totals(run,trials,costs)),strict=True):
        if name=="change"and not records:continue
        for j in range(0,len(records),380):
            output(f"playhousedesk_{name}_{j//380+1:03d}.csv",records[j:j+380])


def verify():
    runs,trials,costs=[list(rows(n,"playhousedesk"))for n in ("runs","items","times")]
    assert runs
    result=totals(runs,trials,costs)
    for name,contents in zip(("visits","probes","summary","change"),result,strict=True):
        assert contents==list(rows(name,"playhousedesk")),name
    for q in result[2]:print("PLAYHOUSE",q["seed"],q["arm"],q["complete"],"complete",q["parity"],"delivered",
                            q["state"],"same state",q["n"],"turns","passed",q["passed"])


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    if len(sys.argv)>1:report(Path(sys.argv[1]))
    verify()
