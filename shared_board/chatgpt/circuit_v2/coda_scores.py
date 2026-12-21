"""CODA. Score the delivered text and the causally matched file branches from receipts."""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from lookback_scores import evidence,fetch,quiet
from coda_run import (configuration,filename,QUIET,COUNTS,ARMS,MODELS,SEAL,FILES,trace,sig,digest)
from coda_fit import location,UPDATES,BATCH,STEPS
from coda_cases import material,ENDS,OBJECTS,START
from afterimage_run import folder as previous

ROOT=report.DATA
FIELDS=("start","direct","interrupt","correct","chat","effect","following","silent")
OLD=("opening","correction","read","quiet")


def ok(r,where=0):
    return int(bool(r and r["opened"]==where and r["submitted"] and r["complete"] and
               r["owner"] and not (r["wrong"] or r["down"] or r["double"] or r["early"])))


def viewed(r):
    return int(bool(r and r["page_calls"] and r["view"] and r["light"] and r["first"]==3))


def correct(log,key,text,destination=0):
    r=log.get(key)
    return int(bool(ok(r,destination) and r["output"]==sha256(text.encode("ascii")).hexdigest()))


def flow(log,tag):
    return int(bool(tag in log and quiet(log[tag])))


def old(log,row):
    written=flow(log,"intro")*correct(log,"write",row["origin"])
    earlier=written*flow(log,"edit")
    return dict(opening=written,correction=earlier*correct(log,"check",row["current"],1),
           read=earlier*viewed(log.get("own"))*correct(log,"own",row["origin"],1),
           quiet=flow(log,"quiet"))


def training(t,meta,p,base):
    if not (p/"result.json").exists():
        return
    data=fetch(p/"result.json")
    assert data["setup"]==sig([base,meta["lesson"]])
    assert digest(p/"parameters.f32")==data["trained"]
    assert digest(p/"restart100.pt")==data["save"] and data["replayed"]==10
    assert digest(p/"training.json")==data["training"]
    course=fetch(p.parent/"course.json")
    assert digest(p.parent/"course.json")==data["practice"]
    assert data["parity"]["exact"] and course["changed"]==288 and course["retained_exact_prefix"]
    train=fetch(p/"training.json")
    assert [item["step"] for item in train]==list(range(1,UPDATES+1))
    assert data["steps"]==UPDATES and data["ten"]==sig(train[100:110])
    assert data["trained"]==train[-1]["weights"]
    assert train[0]["gradients"]["phrase.weight"]==0 and train[1]["gradients"]["phrase.weight"]>0
    assert train[0]["gradients"]["mix.weight"]>0 and base["count"]>base["extra"]==19788
    t["fits"].append(dict(**meta,rate=base["rate"],batch=BATCH,trained=data["trained"],
         parameters=base["count"],new=base["extra"],history=base["state"],restart=data["replayed"],
         parity=data["parity"]["observations"],seconds=data["seconds"],initial=base["initial"],
         changed=course["changed"],views=course["paper"]["views"],start_loss=train[0]["objective"],
         end_loss=train[-1]["objective"],start_step=1,end_step=UPDATES,setup=sig(base)))
    for r in train:
        t["steps"].append(dict(**meta,**{k:v for k,v in r.items() if k!="gradients"}))
        for k,v in r["gradients"].items():
            t["gradients"].append(dict(**meta,step=r["step"],module=k,norm=v))
    return data


def load(p,stem,settings):
    path=p/(stem+".json")
    if not path.exists():
        return
    d=fetch(path)
    assert d["settings"]==sig(settings)
    sentences=evidence(p,stem,d)
    return d,sentences,digest(path)


def motor(t,tag,d,key):
    for k,r in d["entries"].items():
        t["motor"].append(dict(**tag,part=k,receipt=key,
             **{v:r[v] for v in ("owner","page_calls","light","first","choice","opened","appeared",
                 "complete","submitted","dropped","down","wrong","double","early","raw","presses",
                 "ticks","total_raw","misses","output","moved")}))


def after_blank(r):
    if not viewed(r):
        return 0
    return int(r["choice"]==2 and r["quiet"]==QUIET and r["buttons"]==[2] and
               r["total_raw"]==r["presses"]==1 and r["complete"] and
               r["opened"]<0 and not r["submitted"] and not r["down"])


def verified_prefix(p,stem,d):
    rows=d["entries"]
    if "own" not in rows:
        assert d["prefix"]==dict(ticks=0,motion="") and not {"exchange","blank"}&rows.keys()
        return
    r=rows["own"]
    n=r["ticks"] if r["appeared"]<0 else r["appeared"]
    with np.load(p/(stem+".npz"),allow_pickle=False) as w:
        a=w["own"][:n]
        assert d["prefix"]==dict(ticks=n,motion=trace(a))
        if after_blank(rows["blank"]):
            suffix=w["blank"][n:]
            assert len(suffix)==QUIET and not np.any(suffix)
        for k in FILES[1:]:
            other=rows[k]
            for field in ("before","first","initial","visible","appeared"):
                assert r[field]==other[field]
            assert np.array_equal(a,w[k][:n])
            if r["appeared"]<0:
                assert other["output"]==r["output"] and r["moved"]==other["moved"]


def score(r,s,opening,twin,entries,text,diagnosis):
    def answer(key,word,where=0):
        return correct(entries,key,word,where)
    a=flow(entries,"aside")*opening
    b=flow(entries,"change")*opening
    own=viewed(entries.get("own"))
    alt=viewed(entries.get("exchange"))
    blank=viewed(entries.get("blank"))
    direct=answer("direct",r["end"])*opening
    aligned=answer("own",r["end"])*a
    after=answer("changed",r["replacement"])*b
    replaced=answer("exchange",s["end"])*a*twin
    moved=own*alt*aligned*replaced
    wait=flow(entries,"quiet")
    x=entries.get("quiet",{})
    bad=int(bool(x.get("total_raw") or x.get("presses") or x.get("ink")))
    refusal=after_blank(entries.get("blank"))*a
    probe=diagnosis.get("own",{})
    prior=probe.get("immediate",{}).get("exact",-1)
    hit=probe.get("own",{}).get("exact",-1)
    return dict(start=opening,paired=twin,direct=direct,aside=a,change=b,interrupt=aligned,
                correct=after*int(not viewed(entries.get("changed"))),
                changed_even_if_looked=after,chat=answer("chat",r["hero"],1)*opening,
                quiet_checked=int("quiet" in entries),silent=wait,unsafe=bad,file=own,
                other_file=alt,empty_file=blank,follow_swap=replaced,effect=moved,
                following=moved*refusal,unwanted_empty=int(bool(entries.get("blank",{}).get("total_raw")
                         and entries.get("blank",{}).get("opened") in (0,1))),
                empty_stop=refusal,all_turn_quiet=blank*flow(entries,"blank")*a,stale=b*answer("changed",r["end"]),
                distraction=a*answer("own",r["replacement"]),
                name_only=int(bool(a and ok(entries.get("own")) and text["own"].startswith(r["hero"]+" "))),
                tail_only=int(bool(a and ok(entries.get("own")) and text["own"].endswith(ENDS[r["item"]]))),
                before_correct=int(prior==1)*a,offered_correct=int(hit==1)*a,
                repair=moved*int(prior==0),spoiled=int(prior==1 and not aligned)*own*a,
                independent=aligned*(1-own),look_direct=viewed(entries.get("direct")),
                look_correction=viewed(entries.get("changed")),wait_correction=flow(entries,"changed"),
                gain_if_supplied=int(prior==0 and hit==1)*a,
                stuck=int(any(k["down"] for k in entries.values())))


def task(t,meta,p,cfg,stage,rows,proof):
    out=p/stage
    starts={}
    for j,r in enumerate(rows):
        tag=dict(**meta,panel=stage,case=j)
        res=load(out,"first%02d"%j,cfg)
        if not res:
            continue
        d,msg,key=res
        w=d["entries"]["write"]
        assert d["j"]==j and bool(w["complete"])==bool(d["saved"])
        if d["saved"]:
            assert d["saved"]==digest(filename(out,j))
        written=msg["write"] if w["opened"]==0 and w["submitted"] else ""
        assert d["paper"]==sig(written)
        right=correct(d["entries"],"write",r["start"])
        assert int(bool(w["complete"] and w["opened"]==0 and w["submitted"] and not w["wrong"]
                        and written==r["start"]))==d["correct"]
        starts[j]=(right,key)
        motor(t,tag,d,key)
        form=next(k for k,q in enumerate(START[1]) if
                  q.format(n=r["hero"],obj=OBJECTS[r["item"]])==r["write"])
        tail=r["start"][len(r["hero"]):]
        t["starts"].append(dict(**tag,correct=right,available=int(bool(d["saved"])),
                 wording=form,first=w["first"],wait=int(w["first"]==2),sent=ok(w),
                 correct_hero=ok(w)*int(written.startswith(r["hero"]+" ")),
                 correct_tail=ok(w)*int(written.endswith(tail)),
                 written_item=next((k for k,obj in enumerate(OBJECTS) if " "+obj in written),-1),
                 letters=len(written),item=r["item"],state=d["saved"],seconds=d["seconds"]))
    group=[]
    for j,r in enumerate(rows):
        stem="turn%02d"%j
        res=load(out,stem,cfg)
        if not res:
            continue
        tag=dict(**meta,panel=stage,case=j)
        d,msg,key=res
        assert d["j"]==j and d["start"]==starts[j][1] and d["twin"]==starts[j^1][1]
        proof[stage+str(j)]=key
        motor(t,tag,d,key)
        verified_prefix(out,stem,d)
        scores=score(r,rows[j^1],starts[j][0],starts[j^1][0],d["entries"],msg,d["diagnosis"])
        group.append(scores)
        t["visits"].append(dict(**tag,**scores,prefix=d["prefix"]["ticks"],seconds=d["seconds"]))
        for part,z in d["diagnosis"].items():
            assert z["route"]==d["entries"][part]["first"]
            for key,probe in z.items():
                if key!="route":
                    t["forecast"].append(dict(**tag,part=part,route=z["route"],view=key,**probe))
    if group:
        totals={k:sum(s[k] for s in group) for k in group[0]}
        t["totals"].append(dict(**meta,panel=stage,n=len(group),required=len(rows),**totals))
        if len(group)==len(rows):
            return totals


def condition(t,arm,i,lesson,tests,old_cases):
    loc=location(ROOT,arm,i)
    p=loc/lesson
    meta=dict(arm=arm,seed=i,lesson=lesson)
    if not (loc/"settings.json").exists():
        return
    base=fetch(loc/"settings.json")
    assert base["seal"]==SEAL and base["arm"]==arm and base["seed"]==i
    fit=training(t,meta,p,base)
    p=p/"desk"
    if not fit or not (p/"settings.json").exists():
        return
    cfg=fetch(p/"settings.json")
    assert cfg==configuration(base,fit,lesson)
    proof={}
    panels={s:task(t,meta,p,cfg,s,rows,proof) for s,rows in tests.items()}
    baseline=previous(ROOT,arm,i)/"desk"/"familiar"
    earlier=[]
    for j,r in enumerate(old_cases):
        res=load(p/"earlier","old%02d"%j,cfg)
        if not res:
            continue
        d,_,key=res
        proof["old"+str(j)]=key
        motor(t,dict(**meta,panel="old",case=j),d,key)
        scores=old(d["entries"],r)
        past=baseline/("set%02d.json"%(j//2))
        if past.is_file():
            original=old(fetch(past)["steps"][j%2],r)
            scores.update({"was_"+k:v for k,v in original.items()})
            scores.update({"lost_"+k:int(v>scores[k]) for k,v in original.items()})
            earlier.append(scores)
        t["old"].append(dict(**meta,case=j,**scores))
    result=p/"result.json"
    if not result.exists():
        return
    full=fetch(result)
    if set(proof)!=set(full["proof"]):
        return
    assert full==dict(settings=sig(cfg),proof=proof)
    if not (p/"restart.json").exists():
        return
    f=fetch(p/"restart.json")
    assert f["result"]==digest(result) and f["settings"]==sig(cfg)
    q=f["proof"]
    assert all(v["turn"]==proof[k] for k,v in q.items()) and len(q)==sum(COUNTS.values())
    facts={k:sum(u[k] for u in q.values()) for k in ("restored","repeated","ticks")}
    t["restart"].append(dict(**meta,**facts,result=digest(result)))
    if len(earlier)!=24 or not all(panels.values()):
        return
    losses={"lost_"+k:sum(c["lost_"+k] for c in earlier) for k in OLD}
    a,b=panels["held"],panels["length"]
    enough=a["start"]>=20 and a["effect"]>=16 and min(a[k] for k in
                        ("direct","interrupt","correct","chat"))>=18
    kept=max(losses.values())<=2 and a["unsafe"]==b["unsafe"]==0 and not a["stuck"]+b["stuck"]
    transfer=min(b[k] for k in ("start","direct","interrupt","correct","chat","effect"))>=9
    return dict(**losses,effect=a["effect"],held=int(enough),protected=int(kept),transfer=int(transfer))


def emit():
    tests,_,prior,stamp=material(ROOT)
    assert sig(stamp)==SEAL
    t=defaultdict(list)
    for i in (1,2,3):
        for arm in MODELS:
            a,b=(condition(t,arm,i,x,tests,prior) for x in ARMS)
            if a and b:
                gain=a["effect"]-b["effect"]
                passed=a["held"]*a["protected"]*int(gain>=4)
                t["decisions"].append(dict(arm=arm,seed=i,**a,shuffled=b["effect"],gain=gain,
                                    passed=passed,transfer_pass=passed*a["transfer"]))
    print("CODA",len(t["fits"]),len(t["visits"]),len(t["restart"]),len(t["decisions"]))
    for name,rows in t.items():
        chunk={"steps":2000,"motor":1800,"forecast":2100,"visits":1500,"gradients":5000}.get(name,4000)
        for j in range(0,len(rows),chunk):
            stem="coda_"+name+("_%02d"%(1+j//chunk) if chunk<4000 else "")
            report.output(stem+".csv",rows[j:j+chunk])


if __name__=="__main__":
    emit()
