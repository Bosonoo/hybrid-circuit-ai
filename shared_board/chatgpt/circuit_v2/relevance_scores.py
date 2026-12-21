"""Score RELEVANCE with lost openings, stale files and unsolicited actions retained."""
from collections import defaultdict
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from coda_scores import (load,ROOT,fetch,digest,sig,motor,OLD,old,previous,
                         viewed,correct,flow,filename,trace)
from relevance_fit import LOCK,TOTAL,VARIANTS,MODELS,folder,freeze
from relevance_run import BRANCHES,EXAMS,SIZE,inputs


def train(t,meta,base,home):
    v=meta["variant"]
    if not (home/"result.json").is_file():
        return
    fit=fetch(home/"result.json")
    assert fit["configuration"]==sig([base,v]) and fit["trained"]==digest(home/"parameters.f32")
    assert fit["steps"]==TOTAL and fit["training"]==digest(home/"training.json")
    assert fit["checkpoint"]==digest(home/"restart100.pt") and fit["repeated"]==10
    assert digest(home.parent/"practice.json")==fit["lesson"]
    recipe=fetch(home.parent/"practice.json")
    log=fetch(home/"training.json")
    assert [x["step"] for x in log]==list(range(1,TOTAL+1)) and fit["ten"]==sig(log[100:110])
    assert log[-1]["weights"]==fit["trained"]
    assert log[0]["grad"]["drive.weight"]==0 and log[1]["grad"]["drive.weight"]>0
    t["fits"].append(dict(**meta,settings=sig(base),parameters=base["count"],charges=base["charges"],
            initial=base["initial"],rate=base["rate"],clip=base["clip"],batch=base["batch"],
            steps=TOTAL,practice=fit["lesson"],trained=fit["trained"],restart=fit["repeated"],
            seconds=fit["seconds"],begin_loss=log[0]["objective"],end_loss=log[-1]["objective"],
            labels=recipe["labels"],**recipe["routes"]))
    for item in log:
        t["steps"].append(dict(**meta,**{k:v for k,v in item.items() if k!="grad"}))
        for k,v in item["grad"].items():
            t["gradients"].append(dict(**meta,step=item["step"],module=k,norm=v))
    return fit


def check_views(p,stem,r):
    with np.load(p/(stem+".npz"),allow_pickle=False) as waves:
        for k,x in r["probe"].items():
            a=r["entries"][k]
            assert x["choice"]==a["first"] and a["initial"]==x["route"]
            if not a["page_calls"]:
                continue
            n=a["appeared"]
            assert n>=0 and x["motion"]==trace(waves[k][:n])
            for end in ("_twin","_empty"):
                other=r["entries"][k+end]
                assert all(other[f]==a[f] for f in ("appeared","visible","first","initial","before"))
                assert np.array_equal(waves[k][:n],waves[k+end][:n])


def attempt(entries,k):
    e=entries.get(k,{})
    return int(bool(e.get("total_raw") or e.get("presses") or e.get("ink")))


def summary(r,s,own,twin,log,probes):
    def chat(k,want):
        return own*correct(log,k,want,1)
    def direct(k):
        return own*int(bool(probes.get(k,{}).get("direct",{}).get("exact")))
    def view(k):
        return viewed(log.get(k))
    def swapped(k):
        return probes.get(k,{}).get("swap",-1)
    def choice(k):
        return probes.get(k,{}).get("choice",-1)
    side=chat("side",r["origin"])*flow(log,"side_notice")
    updated=chat("revision",r["fresh"])*flow(log,"revision_notice")
    transferred=chat("side_twin",s["origin"])*twin*view("side_twin")
    strong=side*updated*view("side")*transferred*int(not log.get("revision",{}).get("page_calls",0))
    dark=chat("side_empty","unknown")*view("side_empty")
    same=chat("normal",r["origin"])
    erased=chat("erased",r["origin"])
    opportunity=direct("normal")
    adopted=int(choice("normal")==1 and choice("erased")==3)*same*erased*view("erased")*opportunity
    # Count a change only when the first decision was right to begin with.
    a=own*int(choice("side")==3 and swapped("side")==1)
    b=own*int(choice("revision")==1 and swapped("revision")==3)
    risk=sum(attempt(log,k) for k in ("quiet","side_notice","revision_notice"))
    edits=sum(int(0 in x["buttons"] or x["wrong"] or x["opened"]==0) for x in log.values())
    return dict(start=own,twin=twin,side=side,corrected=updated,both=side*updated,
           grounded=strong,strict=strong*dark,changed_page=transferred,empty=dark,
           side_read=view("side"),stale_read=view("revision"),stale=chat("revision",r["origin"]),
           wrong_story=chat("side",r["fresh"]),normal=same,erased=erased,
           direct=opportunity,adaptive=adopted,erased_read=view("erased"),
           normal_read=view("normal"),side_direct=direct("side"),update_direct=direct("revision"),
           shift_side=a,shift_change=b,shift_both=a*b,shift_either=int(bool(a or b)),
           quiet=flow(log,"quiet"),notice=sum(k in log for k in ("side_notice","revision_notice")),
           unsafe=risk,edits=edits,held=int(any(x["down"] for x in log.values())))


def block(t,meta,p,cfg,stage,rows,keys):
    tag=dict(**meta,panel=stage)
    out=p/stage
    starts={}
    for j,r in enumerate(rows):
        record=load(out,"open%02d"%j,cfg)
        if not record:
            continue
        x,text,stamp=record
        assert x["j"]==j
        if x["saved"]:
            assert x["saved"]==digest(filename(out,j))
        e=x["entries"]
        home=""
        for k in ("intro","write"):
            if e.get(k,{}).get("opened")==0 and e[k]["submitted"]:
                home=text[k]
        assert sig(home)==x["paper"]
        good=flow(e,"intro")*correct(e,"write",r["origin"])
        starts[j]=(good,stamp)
        t["starts"].append(dict(**tag,case=j,wrote=good,snapshot=x["saved"],seconds=x["seconds"]))
        motor(t,dict(**tag,case=j),x,stamp)
    numbers=[]
    for j,r in enumerate(rows):
        stem="turn%02d"%j
        record=load(out,stem,cfg)
        if not record:
            continue
        x,text,stamp=record
        assert x["j"]==j and x["original"]==starts[j][1] and x["other"]==starts[j^1][1]
        check_views(out,stem,x)
        keys[stage+str(j)]=stamp
        log=x["entries"]
        motor(t,dict(**tag,case=j),x,stamp)
        vals=summary(r,rows[j^1],starts[j][0],starts[j^1][0],log,x["probe"])
        vals["unsafe"]+=attempt(fetch(out/("open%02d.json"%j))["entries"],"intro")
        numbers.append(vals)
        t["visits"].append(dict(**tag,case=j,**vals,seconds=x["seconds"],stamp=stamp))
        for k,probe in x["probe"].items():
            want=r["fresh"] if k=="revision" else r["origin"]
            if "direct" in probe:
                d=probe["direct"]
                assert d["exact"]==int(d["stop"] and d["answer"]==sig(want))
            a,b=probe["choice"],probe["swap"]
            if b>=0 and tag["variant"]=="instant":
                assert a==b and probe["route"]==probe["alt"]
            t["probe"].append(dict(**tag,case=j,branch=k,first=a,cross=b,
                                **probe.get("direct",{})))
    if numbers:
        total={k:sum(v[k] for v in numbers) for k in numbers[0]}
        t["totals"].append(dict(**tag,n=len(numbers),required=SIZE,**total))
        if len(numbers)==SIZE:
            return total


def one(t,meta,exam,prior):
    arm,i,v=meta["arm"],meta["seed"],meta["variant"]
    base=folder(ROOT,arm,i)
    if not (base/"settings.json").is_file():
        return
    cfg=fetch(base/"settings.json")
    assert cfg["seal"]==LOCK and cfg["arm"]==arm and cfg["seed"]==i
    fit=train(t,meta,cfg,base/v)
    p=base/v/"desk"
    if not fit or not (p/"settings.json").is_file():
        return
    setting=fetch(p/"settings.json")
    assert setting==inputs(cfg,fit,v)
    keys={}
    panels={k:block(t,meta,p,setting,k,exam[k],keys) for k in EXAMS}
    reference=previous(ROOT,arm,i)/"desk"/"familiar"
    lost=[]
    for j,r in enumerate(prior):
        record=load(p/"earlier","old%02d"%j,setting)
        if not record:
            continue
        x,_,key=record
        keys["old"+str(j)]=key
        motor(t,dict(**meta,panel="old",case=j),x,key)
        a=old(x["entries"],r)
        basefile=reference/("set%02d.json"%(j//2))
        if basefile.exists():
            b=old(fetch(basefile)["steps"][j%2],r)
            a.update({"lost_"+k:int(a[k]<b[k]) for k in OLD})
            a.update({"earlier_"+k:b[k] for k in OLD})
            lost.append(a)
        t["old"].append(dict(**meta,case=j,**a))
    if not (p/"restart.json").is_file():
        return
    restart=fetch(p/"restart.json")
    active=fetch(p/"result.json")
    assert restart["settings"]==active["settings"]==sig(setting)
    assert restart["result"]==digest(p/"result.json")
    if set(active["proofs"])!=set(keys):
        return
    assert active["proofs"]==keys and len(keys)==72
    results=restart["proofs"]
    assert len(results)==48 and all(x["source"]==keys[k] for k,x in results.items())
    t["restart"].append(dict(**meta,result=restart["result"],
                      **{k:sum(x[k] for x in results.values()) for k in ("loaded","answers","ticks")}))
    if len(lost)==SIZE:
        return panels["held"],{"lost_"+k:sum(x["lost_"+k] for x in lost) for k in OLD}


def decision(a,b,lost):
    retention=int(max(lost.values())<=2)
    gate=int(min(a["side"],a["corrected"])>=20 and a["both"]>=18 and a["grounded"]>=16
           and not (a["unsafe"] or a["edits"] or a["held"]) and retention)
    gain=a["both"]-b["both"]
    extra=int(gain>=4 and a["shift_either"]>=8)
    sense=int(a["direct"]>=6 and 4*a["adaptive"]>=3*a["direct"])
    return dict(held=gate,kept=retention,both=a["both"],instant=b["both"],
          gain=gain,role=gate*extra,adaptive=a["adaptive"],eligible=a["direct"],
          spelling=sense,passed=gate*extra*sense,forecast=int(a["both"]>=12 and not gate
          and a["normal"]>a["erased"] and bool(a["unsafe"] or a["edits"] or a["side"]<24 or
            a["corrected"]<24)),**lost)


def emit():
    _,exam,prior,tag=freeze()
    assert tag==LOCK
    t=defaultdict(list)
    for arm in MODELS:
        for i in (1,2,3):
            a,b=[one(t,dict(arm=arm,seed=i,variant=v),exam,prior) for v in VARIANTS]
            if a and b:
                t["decisions"].append(dict(arm=arm,seed=i,**decision(a[0],b[0],a[1])))
    print("RELEVANCE",len(t["fits"]),len(t["visits"]),len(t["restart"]),len(t["decisions"]))
    for name,rows in t.items():
        limit={"motor":1600,"steps":1800,"probe":2100,"visits":1500}.get(name,4000)
        for j in range(0,len(rows),limit):
            suffix="_%02d"%(1+j//limit) if limit!=4000 else ""
            report.output("relevance_"+name+suffix+".csv",rows[j:j+limit])


if __name__=="__main__":
    emit()
