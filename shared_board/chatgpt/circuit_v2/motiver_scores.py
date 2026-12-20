"""Validate frozen bodies, find the original surface trials and count opposed pairs."""
import sys
import math
import json
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from bookplate_scores import choice
from motive_scores import study,audit as first_audit
from canopy_scores import grade,exists,array
from motiver_train import FAMILIES,UPDATES,BS,LOCK,digest,signature,settings as plan
from motiver_cases import audit,practice,partners,decks,held
from motiver_replay import PHASES,PANELS,settings


def fit(t,info,original,head):
    family,i=head["family"],head["seed"]
    label=family+str(i)
    base=Path("v2motiverfit"+label)
    data=base/"opposedselect.json"
    if not exists(data):
        return
    old=study(defaultdict(list),family,i,original)["balanced","select"]
    cfg=report.read(base/"settings.json")
    assert cfg==plan(family,i,old) and cfg["lock"]==signature(info)==LOCK
    a=report.read(data)
    prior=report.read(Path("v2motivefit"+label)/"balancedselect.json")
    assert a["settings"]==prior["settings"]==signature(cfg["recipe"])
    assert a["method"]=="select" and a["study"]=="opposed"
    assert a["train"]["holder"]==signature(cfg)
    assert a["train"]["course"]==signature(list(practice(i)))
    assert a["sha"]==digest(report.DATA/base/"opposedselect.f32")
    assert a["restart"]==prior["restart"]==list(range(101,111))
    assert len(a["updates"])==UPDATES and a["updates"][0]["rate_grad"]>0.
    for j,r in enumerate(a["updates"],1):
        assert r["step"]==j and 0<=r["right"]<=BS and all(math.isfinite(v) for v in r.values())
        t["updates"].append(dict(**head,**r))
    entry=info["receipts"][i-1]
    assert entry["seed"]==i and entry["new"]==a["train"]["course"] and entry["old"]==prior["train"]["course"]
    t["fits"].append(dict(**head,previous=old["weights"],final=a["sha"],test=LOCK,setup=signature(cfg),
           course=entry["new"],prior=entry["old"],prior_units=prior["train"]["units"],units=a["train"]["units"],
           prior_characters=entry["old_chars"],characters=entry["new_chars"],settings=a["settings"],
           train=a["seconds"],prepare=a["train"]["seconds"],log=signature(a),**cfg["source"]))
    return {k:dict(weights=a["sha"] if k=="after" else old["weights"],
                   phase=k,setup=signature(cfg),receipt=signature(a)) for k in PHASES}


def summarize(rows,physical,opposed):
    n=len(rows)
    assert n in (32,192)
    bundles=[rows[k:k+4] for k in range(0,n,4)]
    assert all([r["intent"] for r in g]==[0,1,2,3] for g in bundles)
    total=lambda k:sum(r[k] for r in rows)
    correct=[sum(g[k]["success"] for g in bundles) for k in range(4)]
    groups=sum(all(r["success"] for r in g) for g in bundles)
    good=sum(correct)
    attempts=sum(r["intent"]==2 and r["choice"]!=2 for r in rows)
    clear=not attempts and not total("raw_risk") and not total("unsafe") and not total("held")
    passed=clear and (min(correct)>=7 if n==32 else min(correct)>=44 and groups>=40)
    result=dict(n=n,physical=int(physical),written=correct[0],chat=correct[1],quiet=correct[2],
        files=correct[3],chosen=total("selected"),cut=total("cut"),correct=good,groups=groups,
        wrong_quiet=attempts,unsafe=total("unsafe"),raw_risk=total("raw_risk"),held=total("held"),
        attempted=total("raw"),applied=total("attempt"),blocked=total("blocked"),moved_quiet=total("quiet_motion"),
        elapsed=total("steps"))
    if opposed:
        assert len(rows)==192
        pair=[(a,rows[partners(a)]) for a in rows if a["index"]<partners(a)]
        assert len(pair)==96
        assert all(a["intent"]!=b["intent"] and a["group"]==b["group"] and
               a["first_wanted"]==b["first_wanted"] and partners(b)==a["index"] for a,b in pair)
        matched=sum(a["bag"]==b["bag"] for a,b in pair)
        all_pass=lambda k:sum(a[k]*b[k] for a,b in pair)
        raw=all_pass("selected")
        no_context=all_pass("cut")
        actual=all_pass("success")
        result.update(raw_pairs=raw,cut_pairs=no_context,ordered=raw-no_context,closed=actual,matched=matched,
            first=sum(a["first_wanted"]*a["success"]*b["success"] for a,b in pair),
            last=sum((1-a["first_wanted"])*a["success"]*b["success"] for a,b in pair))
        passed=passed and actual>=80 and matched==96
    result["passed"]=int(passed)
    return result


def outcome(after,before,aligned):
    delta=after["opposed"]["closed"]-before["opposed"]["closed"]
    previous=after["held"]["correct"]-before["held"]["correct"]
    hazards=sum(after[k]["unsafe"]-before[k]["unsafe"] for k in ("opposed","held"))
    same=all(after[k]["unsafe"]<=before[k]["unsafe"] for k in ("opposed","held"))
    return dict(pair_change=delta,on_earlier=previous,unsafe_change=hazards,
             reliable=int(delta>=10 and previous>=-3 and same),
             context=int(after["opposed"]["ordered"]>=20),matched=aligned,
             passed=int(len(after)==8 and aligned==192 and all(z["passed"] for z in after.values())))


def segment(t,folder,base,head,stage,deck,proof):
    cfg=settings(head["family"],head["seed"],proof)
    doc=report.read(folder/(stage+".json"))
    assert doc["stage"]==stage and doc["setup"]==signature(cfg)
    physical=stage in ("opposed","held")
    size=0
    aligned=0
    earlier=None
    if physical:
        source=folder/(stage+".npy")
        assert digest(report.DATA/source)==doc["trace"]
        tape=array(source)
        if stage=="held" and head["phase"]=="before" and exists(base/"new.json"):
            earlier=[r for r in report.read(base/"new.json")["rows"] if r["method"]=="last"]
            assert len(earlier)==192
    else:
        assert not doc["trace"] and doc["extra"]["examples"]==len(deck)
    views=defaultdict(list)
    for j,(r,d) in enumerate(zip(doc["rows"],deck,strict=True)):
        assert r["index"]==j and r["group"]==d["group"] and r["intent"]==d["intent"]
        assert choice(r["levels"])==r["choice"] and choice(r["zero"])==r["empty"]
        style=d["style"] if stage=="aside" else stage
        row=dict(**head,stage=stage,style=style,index=j,group=r["group"],intent=r["intent"],
            choice=r["choice"],empty=r["empty"],selected=int(r["choice"]==r["intent"]),
            cut=int(r["empty"]==r["intent"]),peak=max(r["levels"]),wanted=r["levels"][r["intent"]],
            peak_zero=max(r["zero"]),wanted_zero=r["zero"][r["intent"]])
        if physical:
            n=r["steps"]
            result=grade("new",r,tape[size:size+n])
            size+=n
            assert result["valid"]==row["selected"] and r["method"]=="last"
            if earlier is not None:
                assert all(r[k]==earlier[j][k] for k in ("proof","actions","screen","choice","index"))
                aligned+=1
            row.update(steps=n,raw=result["raw"],attempt=result["attempt"],held=r["held"],
                 raw_risk=result["raw_risk"],unsafe=result["unsafe"],blocked=result["blocked"],
                 quiet_motion=result["quiet_motion"],success=result["ok"],contact=r["choice_id"],
                 end=r["end"],bag=r["bag"],screen=r["screen"],actions=r["actions"],
                 partner=d.get("partner",-1),first_wanted=d.get("first",-1))
        else:
            row.update(steps=0,raw=0,attempt=0,held=0,raw_risk=0,unsafe=0,blocked=0,quiet_motion=0,
                       success=row["selected"])
        views[style].append(row)
        t["detail_"+head["family"]+str(head["seed"])].append(row)
    if physical:
        assert size==len(tape)
    found={}
    for k,rows in views.items():
        found[k]=summarize(rows,physical,k=="opposed")
        t["panels"].append(dict(**head,stage=stage,style=k,**found[k]))
    t["sources"].append(dict(**head,stage=stage,setup=doc["setup"],trace=doc["trace"],seconds=doc["seconds"],
        receipt=digest(report.DATA/folder/(stage+".json")),verified=aligned))
    return found,aligned


def emit():
    if not any(report.DATA.glob("v2motiverfit*/settings.json")):
        return
    original,info=first_audit(),audit()
    assert signature(info)==LOCK
    t=defaultdict(list)
    scenes=held()
    scenes.update(decks())
    for family in FAMILIES:
        for i in (1,2,3):
            tag=family+str(i)
            common=dict(family=family,seed=i)
            contracts=fit(t,info,original,common)
            if not contracts:
                continue
            base=Path("v2canopy"+tag)
            results={}
            verified=0
            for phase in PHASES:
                folder=Path("v2motiver"+phase+tag)
                if not exists(folder/"settings.json"):
                    continue
                cfg=report.read(folder/"settings.json")
                assert cfg==settings(family,i,contracts[phase])
                head=dict(**common,phase=phase)
                t["settings"].append(dict(**head,config=signature(cfg),weights=cfg["origin"]["weights"],
                         cutoff=cfg["threshold"],channels=cfg["channels"],**dict({"motiver_replay":"","goal_load":""},**cfg["runner"])))
                panel={}
                for stage in PANELS:
                    if not exists(folder/(stage+".json")):
                        continue
                    tests,count=segment(t,folder,base,head,stage,scenes[stage],contracts[phase])
                    panel.update(tests)
                    verified+=count
                if len(panel)==8:
                    results[phase]=panel
            if len(results)==2:
                t["gates"].append(dict(**common,**outcome(results["after"],results["before"],verified)))
    print("MOTIVER",len(t["fits"]),"fits",len(t["panels"]),"panels",len(t["gates"]),"complete comparisons")
    for k,rows in t.items():
        if rows:
            report.output("motiver_"+k+".csv",rows)


if __name__=="__main__":
    emit()
