"""Rebuild direct contact tests. Logged prompts and synthetic examples stay private."""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report

LEADS=("plain","change","imagine","suppose","actually","perhaps","affirm","withdraw")
LEARNED=("sorry","wait","correction")
NEW=("well","really","instead","maybe","imagine if","i wonder if")
DECKS={"fresh":24110023,"long":24110024}
DIRECT=("n","rank","supported","opened","extra","draft","sign","refused","changed","exact","other","kept","right")


def read_if(p):
    return report.read(p) if (report.DATA/p).is_file() else None


def recount(contact):
    rows=contact["groups"]
    total=rows["all"]
    for prefix in ("turn/","skill/"):
        parts=[z for k,z in rows.items() if k.startswith(prefix)]
        for k in total:
            assert total[k]==sum(r[k] for r in parts)
    by_skill=[z["remain"]/z["trials"] for k,z in rows.items() if k.startswith("skill/") and z["trials"]>=50]
    worst=max(by_skill)
    unknown=rows["turn/unknown"]
    (starts,before,left),(opens,after,held)=contact["totals"]
    assert starts==opens>0 and before==left and min(held,after)>=0
    gain=2*unknown["remain"]<=unknown["wrong"]
    progress=4*total["residual"]<=total["conflicts"]
    good=worst<.01
    clean=total["lost"]==0
    assert contact["gates"]==dict(worst=worst,improved=gain,progress=progress,empty=held==0,clean=clean,good=good)
    extra=sum(r["remain"] for k,r in rows.items() if k.startswith("skill/") and k!="skill/fact")
    return dict(**total,starts=opens,left=left,held=held,unknown_old=unknown["wrong"],
        unknown_new=unknown["remain"],other_skills=extra,**contact["gates"],
        echoes=good and clean and progress and gain and not held,entry=good and not held and not extra)


def onsets(rows,trained):
    expected=set(LEADS)
    if trained:
        expected.update((*LEARNED,*NEW))
    seen=set()
    buckets=defaultdict(list)
    for r in rows:
        arm=r.get("arm","greet")
        assert arm in (("trained","shift","off") if trained else ("greet",))
        assert r["form"] in (0,1)
        key=(arm,r["form"],r["label"])
        assert key not in seen
        seen.add(key)
        assert (r["label"] in NEW)==r.get("fresh",False)
        assert r["n"]==240 and r["right"]==r["exact" if r["positive"] else "kept"]
        assert all(0<=r[k]<=240 for k in DIRECT)
        buckets[arm,r["label"]].append(r)
    assert {k[1] for k in buckets}==expected
    assert {k for k in buckets if k[0] in ("off","shift")}==({("off","actually"),("shift","actually")} if trained else set())
    assert all(len(batch)==2 and batch[0]["positive"]==batch[1]["positive"] for batch in buckets.values())
    for (arm,label),batch in sorted(buckets.items()):
        positive=batch[0]["positive"]
        limit=.95 if label in NEW and positive else 1. if trained or not positive else .99
        both=all(r["right"]>=limit*r["n"] and not r["other"] for r in batch)
        yield dict(arm=arm,label=label,positive=positive,transfer=label in NEW,
           form0=next(r["right"] for r in batch if r["form"]==0),
           form1=next(r["right"] for r in batch if r["form"]==1),
           **{k:sum(r[k] for r in batch) for k in DIRECT},gate=both)


def emit():
    cuts=[]
    totals=[]
    details=[]
    fits=[]
    gates=[]
    checks={}
    for seed in (1,2,3):
        learned=read_if(f"v2inflect{seed}/inflect.json")
        if learned:
            s=learned["training"]
            assert learned["seed"]==seed and learned["added"]==7674 and learned["solves"]==1
            assert not learned["updates"] and learned["verified"] and not learned["os_input"]
            assert learned["source"]==report.read(f"v2greet{seed}/greet.json")["sha256"]
            assert s["events"]==3072 and s["counts"]==[512]*6 and s["practice"]==384
            replay=read_if(f"v2inflect{seed}/verification.json")
            if replay:
                assert replay["original_file_unchanged"]==learned["sha256"] and replay["training_repeat_gap"]==0
            neutral=not any(learned["check"]["neutral"]) and not learned["check"]["cut"]
            fits.append(dict(seed=seed,sha256=learned["sha256"],source=learned["source"],neutral=neutral,
                            repeated=bool(replay),added=learned["added"],seconds=learned["seconds"],
                            legacy=learned["legacy"],lost=learned["lost"],
                            **report.subset(s,"events right practice peak penalty background digest")))
        for stage,words,visits in (("greet","crossing","echoes"),("inflect","inflectwords","inflectvisitors")):
            base=Path(f"v2{words}{seed}")
            trained=stage=="inflect"
            d=read_if(base/("words.json" if trained else "crossing.json"))
            if d:
                config=report.read(base/"settings.json")
                assert config["sha256"]==report.read(f"v2{stage}{seed}/{stage}.json")["sha256"]
                assert d["seed"]==seed
                cuts.extend(dict(seed=seed,stage=stage,**r) for r in onsets(d["rows"],trained))
            for deck,origin in DECKS.items():
                directory=Path(f"v2{visits}{seed}")
                record=read_if(directory/(deck+".json"))
                if not record:
                    continue
                assert record["seed"]==seed and record["origin"]==origin and record["deck"]==deck
                assert checks.setdefault(deck,record["text"])==record["text"]
                root=dict(seed=seed,stage=stage,deck=deck)
                totals.append(dict(**root,stimulus=record["text"],**recount(record),seconds=record["seconds"]))
                details.extend(dict(**root,group=k,**v) for k,v in sorted(record["groups"].items()))
        if not learned:
            continue
        items=[r for r in cuts if r["seed"]==seed and r["arm"]=="trained"]
        sessions=[r for r in totals if r["seed"]==seed and r["stage"]=="inflect"]
        if not items:
            continue
        correction=all(r["gate"] for r in items if not r["transfer"])
        transfer=all(r["gate"] for r in items if r["transfer"])
        eligible=(correction and fits[-1]["neutral"] and learned["legacy"]==12 and not learned["lost"]
                  and len(sessions)==2 and all(r["entry"] for r in sessions))
        gates.append(dict(seed=seed,familiar=correction,novel=transfer,visitor_decks=len(sessions),
                      direct_entry=eligible,extended_entry=eligible and transfer))
    for name,data in (("inflect_gates",gates),("inflect_fit",fits),("crossing",cuts),
                      ("echoes",totals),("echoes_groups",details)):
        if data:
            report.output(name+".csv",data)


if __name__=="__main__":
    emit()
