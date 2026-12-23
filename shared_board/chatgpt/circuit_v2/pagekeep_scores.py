"""PAGEKEEP. Verify numerical bundle and independent trajectory evidence."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from broadsheet_scores import performance,Tokenizer,report,H,world,w
import bookroom_scores as prior
import pagewire_scores as double
from pagekeep_run import ARMS,scripts,place,trials as trials_c
from bookstand_cell import sha


def bundle(t,i):
    p=place(Path("."),i)
    if not (H/p/"port.json").is_file():return False
    info=report.read(p/"port.json")
    assert info["seed"]==i and info["default"]=="keep" and info["files"]==scripts()
    linked=Path(f"v2bookroomlinked{i}")/"port.json"
    source=report.read(linked)
    assert report.FILES[linked.as_posix()]==info["earlier"]
    assert info["previous"]==source["policy"] and info["face"]==source["face"]
    z=info["numbers"]
    assert all(z[k]==v for k,v in source["numbers"].items() if k!="interface")
    assert z["valve"]==4627 and z["kept"]==17293 and z["brake"]==279
    for tag,link in (("switched",f"v2secondpost{i}/delayed.json"),("switch_config",f"v2secondpost{i}/settings.json"),
        ("recovered",f"v2secondpost{i}/delayed_replay.json"),("device_fit",f"v2keepword{i}/rc_paired.json"),
        ("device_teacher",f"v2keepword{i}/replay.json"),("device_hand",f"v2pinionr{i}/replay.json")):
        entry=report.read(Path(link))
        assert info["training"][tag]==report.FILES[link]
        if tag=="device_fit":assert entry["training"]["trained"]==z["interface"]
        if tag=="switched":assert entry["final"]==info["training"]["switch_fit"]
    assert sha(H/p/"bundle.npz")==info["policy"]
    assert z["activity"]==30015 and z["links"]==21353 and z["stop"]==313 and z["switch"]==263
    assert z["temporary"]==17292 and z["vocabulary"]==131
    for name,key in (("bridge",f"v2bridgeworkonceballadlarge{i}/replay.json"),
                     ("reader",f"v2knotwork{i}/recent.json"),("timeline",f"v2relaytime{i}/restore.json")):
        report.read(Path(key))
        assert info["training"][name]==report.FILES[key]
    t["bundles"].append(dict(seed=i,face=info["face"],policy=info["policy"],parent=source["policy"],
           source=info["earlier"],payload=info["bytes"],method=w.stamp(info["files"]),
           seal=report.FILES[(p/"port.json").as_posix()],**{"pin_"+k:v for k,v in info["training"].items()},**z))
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
        record=source["record"]
        assert w.stamp(row)==record["identity"]and not record["down"]
        fingerprints.append(record["snapshot"])
        if j>=16:assert fingerprints[j]==fingerprints[j-4]
        header=dict(**key,case=j,peer=row["peer"])
        items=performance(tok,row,record,header)
        assert len(items)==4
        for item,v in zip(items,record["through"],strict=True):
            for name in ("word","peak","gate","write","spread","retained"):item[name]=v[name]
            assert 0<=v["gate"]<=1 and 0<=v["write"]<=1 and 0<=v["peak"]<=1
            assert -1<=v["word"]<131
            used=v["accepted"] and not(row["task"]=="contact"and record["held"]and item["turn"]==1)
            assert bool(used)==bool(v["retained"])
        t["turns"].extend(items)
        t["visits"].append(dict(**header,task=row["task"],form=row["form"],tick=record["boundary"],
           snapshot=record["snapshot"],archive=source["seal"],receipt=proof["records"][label],held=record["held"],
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


from pagekeep_totals import recount
from knotwork_cases import contacts


def study(t,i,tok):
    if not bundle(t,i):return
    _,words,_=contacts(H,i)
    for group in trials_c.SERIES:
        for a in ARMS:one(t,tok,a,i,group)
        if not any(z["seed"]==i and z["panel"]==group for z in t["decision"]):continue
        prior.one(t,tok,"linked",i,group)
        double.one(t,tok,"double",i,group)
        plans=trials_c.panels(group)
        for z in t["turns"]:
            if z["seed"]!=i or z["panel"]!=group:continue
            row=plans[z["case"]]
            slot=z["slot"]
            expected=row["changed"]["tool"]if slot=="new"else row["original"].get(slot)
            z["target_idx"]=words.index(expected)if slot in ("new","job","tool")else -1
            if z["arm"]not in ARMS:
                z.pop("cycles",None)
                z.update(word=-1,peak=0.,gate=0.,write=0.,spread=0.,retained="")


def results():
    t=defaultdict(list)
    tok=Tokenizer.from_file(str(H/"v2books/edition1/alphabet.json"))
    for i in range(1,4):study(t,i,tok)
    recount(t)
    return t


def emit():
    t=results()
    for k,v in t.items():
        for j in range(0,len(v),400):report.output("pagekeep_%s_%02d.csv"%(k,j//400+1),v[j:j+400])
    print("PAGEKEEP",{k:len(v)for k,v in t.items()})


if __name__=="__main__":emit()
