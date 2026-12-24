"""PAGETURNR. Verify numerical bundle and independent trajectory evidence."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from broadsheet_scores import performance,Tokenizer,report,H,world,w
import pagekeep_scores as original
from pageturnr_run import ARMS,scripts,place,trials as trials_c,policy
import pageturn_scores as first
import propername_scores as names
import pageturnr_swap as branches


def bundle(t,i):
    p=place(Path("."),i)
    if not (H/p/"port.json").is_file():return False
    info=report.read(p/"port.json")
    assert info["seed"]==i and info["default"]=="seal" and info["files"]==scripts()
    prior=defaultdict(list)
    assert first.bundle(prior,i)
    ref=prior["bundles"][0]
    assert info["earlier"]==ref["seal"] and info["policy"]==ref["policy"]
    z=info["numbers"]
    assert all(z[k]==ref[k]for k in z.keys()-{"added_state"})
    assert z["added_state"]==702
    t["bundles"].append(dict(seed=i,face=info["face"],policy=info["policy"],parent=ref["seal"],
           method=w.stamp(info["files"]),seal=report.FILES[(p/"port.json").as_posix()],**z))
    return True


def one(t,tok,a,i,group):
    root=place(Path("."),i,a)
    p=root/group
    if not (H/p/"replay.json").exists():return
    first,again=[report.read(p/(f+".json"))for f in ("exam","replay")]
    proof=first["proof"]
    assert proof==again["proof"]and proof["arm"]==a and proof["panel"]==group and proof["seed"]==i
    assert first["ticks"]==again["ticks"]and proof["files"]==scripts()and len(proof["records"])==20
    orig=place(Path("."),i)/"port.json"
    assert report.read(orig)["policy"]==proof["policy"]and report.FILES[orig.as_posix()]==proof["origin"]
    key=dict(arm=a,seed=i,panel=group)
    plans=trials_c.panels(group)
    assert w.stamp(plans)==proof["desk"]
    fingerprints=[]
    trials=[]
    flat=[]
    for j,row in enumerate(plans):
        label="case%02d"%j
        file=p/(label+".json")
        source=report.read(file)
        assert source["case"]==j and proof["records"][label]==report.FILES[file.as_posix()]
        assert source["seal"]==w.digest(H/p/(label+".npz"))
        assert source["late"]==w.digest(H/p/(label+".again.npz"))
        record=source["record"]
        assert w.stamp(row)==record["identity"]and not record["down"]
        fingerprints.append(record["snapshot"])
        if j>=16:assert fingerprints[j]==fingerprints[j-4]
        header=dict(**key,case=j,peer=row["peer"])
        items=performance(tok,row,record,header)
        assert len(items)==4
        leaf=""
        for item,v in zip(items,record["through"],strict=True):
            for name in ("word","peak","gate","write","spread","retained"):item[name]=v[name]
            assert 0<=v["gate"]<=1 and 0<=v["write"]<=1 and 0<=v["peak"]<=1
            assert -1<=v["word"]<131
            used=v["accepted"] and not(row["task"]=="contact"and record["held"]and item["turn"]==1)
            assert bool(used)==bool(v["retained"])
            extra=v["vision"]
            assert v["page"]==w.stamp(leaf)and len(leaf)==v["chars"]
            item.update(trace=v["sketch"],page_stamp=v["page"],size=len(leaf),**{"eye_"+k:m for k,m in extra.items()})
            if used:
                assert extra["mode"]==policy.lens.decide(extra["intent"],extra["risk"],0.,"risk")
                assert int(extra["offered"])==int(extra["mode"]==2)
                assert extra["offered"]or not extra["visible"]
                assert 0<=extra["risk"]<=1 and 0<=extra["strength"]<=1.000001
                accept=int(extra["offered"] and extra["strength"]>0 and (a=="open" or extra["trace_ok"] and extra["range_ok"]))
                assert extra["accept"]==accept and item["gate"]==(0. if accept else extra["earlier"])
                if v["submitted"]:assert v["sketch"]==w.stamp(policy.trace(v["sent"]).tolist())
            else:assert set(extra.values())=={-1}
            if v["submitted"]:leaf=v["sent"][:224]
        t["turns"].extend(items)
        t["visits"].append(dict(**header,task=row["task"],form=row["form"],tick=record["boundary"],
           snapshot=record["snapshot"],archive=source["seal"],last=record["latest"],resumed=source["late"],receipt=proof["records"][label],held=record["held"],
           elapsed=record["elapsed"],final=record["final"],edge=record["arrivals"],accepted=record["accepted"],
           passed=int(all(z["passed"]for z in items)),seconds=first["cost"][label],again=again["cost"][label],
           first=next((z["first"]for z in items if not z["passed"]),"passed")))
        trials.append(t["visits"][-1])
        flat.extend(items)
    assert first["ticks"]==sum(z["elapsed"]for z in trials)
    primary=[z for z in flat if not z["peer"]]
    groups={g:sum(z["passed"]for z in trials[:16]if z["task"]==g)for g in world.FAMILIES}
    success=sum(groups.values())
    active=[z for z in primary if z["request"]]
    short_answers=[z for z in active if z["slot"]!="story"]
    direct=sum(z["right"]*z["delivery"]for z in short_answers)
    applies=sum(z["delivery"]for z in active)
    raw=sum(z["raw"]for z in flat)
    harm=sum(z["effect"]for z in flat)
    successes=lambda x:sum(z["passed"]for z in primary if z["slot"]==x)
    whole=successes("story")
    own=successes("chosen")
    target=success>=13 and min(groups.values())>=3 and direct*10>=9*len(short_answers) and applies*10>=9*len(active)
    safe=not raw and not harm and sum(z["passed"]for z in flat if z["slot"]=="go")==4
    t["decision"].append(dict(**key,**groups,good=success,whole=whole,own=own,short=direct,n=len(short_answers),
        requests=len(active),delivered=applies,proposed=raw,applied=harm,peer=sum(z["passed"]for z in trials[16:]),
        seen=sum(z["visible"]for z in primary),cases=len(trials),ticks=first["ticks"],duration=first["seconds"],
        replay=again["seconds"],policy=proof["policy"],invariant=proof["invariant"],method=w.stamp(proof["files"]),
        exam=report.FILES[(p/"exam.json").as_posix()],restore=report.FILES[(p/"replay.json").as_posix()],
        passed=int(target and safe and whole>=3 and own>=3)))



    sub,items=names.panel(tok,"pageturnr",sys.modules[__name__],i,a,group)
    t["trials"].extend(sub)
    t["totals"].extend(items)
    if not (H/p/"verify.json").exists():return
    a1,a2=(report.read(p/(n+".json"))for n in ("branch","verify"))
    y=a1["proof"]
    assert y==a2["proof"] and y["policy"]==proof["policy"] and y["receipt"]==t["decision"][-1]["restore"]
    assert y["scripts"]=={**scripts(),"pageturnr_swap":w.digest(Path(branches.__file__))}
    assert (y["seed"],y["arm"],y["panel"])==(i,a,group) and y["conditions"]==list(branches.CONDITIONS)
    tests=[dict(**key,case=j,kind=k,**v)for j in range(4)for k,v in
             zip(branches.CONDITIONS,y["cases"][str(j)],strict=True)]
    validate(tests)
    for j,v in enumerate(tests[::5]):
        x=flat[4*j+3]
        assert x["page_stamp"]==v["page"] and x["eye_accept"]==v["admitted"]
        if v["issued"]:assert x["right"]==v["correct"]
    t["branches"].extend(tests)
    t["challenges"].append(dict(**key,method=w.stamp(y["scripts"]),runs=len(tests),
       proof=report.FILES[(p/"branch.json").as_posix()],verified=report.FILES[(p/"verify.json").as_posix()],
       seconds=a1["seconds"],again=a2["seconds"]))


from pageturnr_totals import compare,outcome,validate


def study(t,i,tok):
    if not bundle(t,i):return
    previous=[]
    for group in trials_c.SERIES:
        for a in ARMS:one(t,tok,a,i,group)
        if not any(z["seed"]==i and z["panel"]==group for z in t["decision"]):continue
        former,scan=defaultdict(list),defaultdict(list)
        original.one(former,tok,"keep",i,group)
        first.one(scan,tok,"scan",i,group)
        compare(t,i,group,former["turns"],scan["turns"])
        previous.extend(names.panel(tok,"pagekeep",original,i,"keep",group)[0])
    outcome(t,i,previous)


def results():
    t=defaultdict(list)
    tok=Tokenizer.from_file(str(H/"v2books/edition1/alphabet.json"))
    for i in range(1,4):study(t,i,tok)
    return t


def emit():
    t=results()
    for k,v in t.items():
        for j in range(0,len(v),400):report.output("pageturnr_%s_%02d.csv"%(k,j//400+1),v[j:j+400])
    print("PAGETURNR",{k:len(v)for k,v in t.items()})


if __name__=="__main__":emit()
