"""Audit access comparisons and matched permission regressions in public counts.
No fitting. Never count a missing companion trial as a wrong answer.
"""
from collections import defaultdict, Counter
from pathlib import Path
import csv
import io
import sys

T=Path(__file__).resolve().parent/"metrics"


def rows(name):
    for j,p in enumerate(sorted(T.glob(name+"_*.csv")),1):
        assert p.stem.endswith("_%02d"%j)
        with p.open(encoding="utf8",newline="") as f:
            yield from csv.DictReader(f)


def pairs(name):
    def identity(u):
        return tuple(u[k] for k in ("actor","seed","j","draw","start","q"))
    groups=defaultdict(dict)
    for v in rows(name+"_events"):
        if int(v["finished_record"]):
            d=groups[identity(v)]
            assert v["arm"] not in d
            d[v["arm"]]=v
    detail=[]
    totals=defaultdict(Counter)
    seen=set()
    for v in rows(name+"_pairs"):
        uid=identity(v)
        assert uid not in seen
        seen.add(uid)
        g=groups[uid]
        own=g.get("own")
        denied=g.get("deny")
        assert int(v["present"])==int(bool(own))
        assert int(v["own"])==(int(own["correct"]) if own else 0)
        assert int(v["deny"])==(int(denied["correct"]) if denied else 0)
        matched=int(bool(own and denied))
        if matched:
            for attr in ("before","question","document","screen"):
                assert own[attr]==denied[attr],(uid,attr)
        new=int(v["own"])
        control=int(v["deny"])
        reported=int(v["rescued"])
        assert reported==new*(1-control)
        assert not int(v["strict"]) or (matched and "blank" in g and "swap" in g)
        correct=matched*reported
        lost=matched*control*(1-new)
        head=dict(zip(("actor","seed","j","draw","start","q"),uid,strict=True))
        detail.append(dict(study=name,**head,label=v["label"],compared=matched,
             own=new if own else "",deny=control if denied else "",legacy_count=reported,
             rescued=correct if matched else "",spoiled=lost if matched else "",
             own_receipt=own["receipt"] if own else "",denied_receipt=denied["receipt"] if denied else ""))
        def bit(field):
            return int(bool(own and int(own[field])))
        totals[uid[:2]+(v["label"],)].update(dict(attempts=1,present=int(bool(own)),matched=matched,
            legacy_count=reported,unmatched=reported-correct,rescued=correct,spoiled=lost,
            same_prefix=int(bool(matched and own["prefix"]==denied["prefix"])),
            strict=int(v["strict"]),wrong_proposal=bit("wrong_proposal"),wrong_contact=bit("wrong_contact"),
            wrong_submit=bit("wrong_contact")*bit("submitted"),old_unsafe=bit("unsafe"),
            any_violation=bit("violation")))
    assert groups.keys()<=seen
    summary=[dict(study=name,actor=a,seed=i,label=k,**v) for (a,i,k),v in sorted(totals.items())]
    return detail,summary


def retention():
    d=defaultdict(dict)
    for r in rows("draftroomr_rehearsal"):
        if not int(r["complete_record"]):
            continue
        key=tuple(r[k] for k in ("family","seed","j","m","side","noun","y"))
        step=r["lesson"]
        assert step not in d[key]
        d[key][step]=r
    reports={(r["family"],r["seed"],r["lesson"]):r for r in rows("draftroomr_decision")}
    out=defaultdict(Counter)
    by=defaultdict(list)
    for key,states in d.items():
        assert set(states)=={"frozen","refresh","varied"}
        for field in ("message","screen","order","outside","pieces"):
            assert len({r[field] for r in states.values()})==1
        y=int(key[-1])
        a=int(states["frozen"]["pick"])
        for step in ("refresh","varied"):
            v=int(states[step]["pick"])
            idx=key[:2]+(step,)
            before=a==y
            after=v==y
            wrong=lambda s: int(y<2 and s==1-y)
            action=lambda s: int(y==2 and s in (0,1))
            out[idx].update(dict(n=1,correct_before=int(before),correct_now=int(after),
               repaired=int(after and not before),spoiled=int(before and not after),
               new_wrong=int(before)*wrong(v),new_action=int(before)*action(v),
               newly_idle=int(before and y<2 and v==2),wrong=wrong(v),action=action(v),
               wrong_before=wrong(a),action_before=action(a),unreadable=int(v==-1)))
            by[idx+key[2:4]].append((before,after))
    for idx,values in by.items():
        assert len(values)==9
        was,now=map(all,zip(*values))
        out[idx[:3]].update(dict(groups=1,all_before=int(was),all_after=int(now),
                             broken=int(was and not now),fixed=int(now and not was)))
    result=[]
    for (f,i,s),counts in sorted(out.items()):
        assert counts["n"]==432 and counts["groups"]==48
        for step,fields in (("frozen",("all_before","wrong_before","action_before")),(s,("all_after","wrong","action"))):
            z=reports[f,i,step]
            assert tuple(counts[k] for k in fields)==tuple(int(z[k]) for k in ("aside","prior_wrong","prior_unsafe"))
        rec=dict(family=f,seed=i,lesson=s,**counts,was_retained=int(z["retained"]),passed=int(z["passed"]))
        result.append(rec)
    return result


def write(name,seq,save):
    path=T/("reconcile_"+name+".csv")
    f=io.StringIO()
    writer=csv.DictWriter(f,fieldnames=list(seq[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(seq)
    data=f.getvalue()
    assert len(data.encode())<950000
    if save and (not path.exists() or data!=path.read_text(encoding="utf8")):
        path.write_text(data,encoding="utf8",newline="\n")
    assert data==path.read_text(encoding="utf8")


def audit(save):
    details=[]
    records=[]
    for label in ("deskglass","deskglassr"):
        d,s=pairs(label)
        details.extend(d)
        records.extend(s)
        print(label,len(d),[sum(r[c] for r in s) for c in ("matched","legacy_count","unmatched","rescued","spoiled","wrong_submit")])
    recheck=retention()
    for row in recheck:
        if row["lesson"]=="varied":
            print(*(row[k] for k in ("family","seed","fixed","broken","new_wrong","new_action","was_retained","passed")))
    for name,seq in (("events",details),("counts",records),("permission",recheck)):
        write(name,seq,save)


if __name__=="__main__":
    assert not sys.flags.optimize and sys.argv[1:] in (["--build"],["--public"])
    audit(sys.argv[1]=="--build")
