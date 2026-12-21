"""CONSULTR. Keep counterpart losses and failed prefixes in the denominator."""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import consultr_run as revised
import consultr_pair as trial
from consult_scores import (ROOT,MODELS,SIZE,fetch,sig,digest,collect,publish,delivery,clean,quiet,
                       evidence,menu,objective,archive,folder,original)
from consultr_cases import panel


def benefit(x,events,msg,what,other,word,member,prefix):
    goal=member["fresh"] if what=="revision" else member["origin"]
    a=x["probe"].get(what)
    if a and "direct" in a:
        line=events[what]
        assert line["initial"]==a["route"] and line["first"]==a["choice"]
        z=objective(dict(a,offered=a["pages"]),events,msg,what,goal,word,other)
        output=int(z["success"] and not z["unsafe"] and prefix)
        old=int(delivery(line) and msg[what]==member["origin"])
        newer=int(delivery(line) and msg[what]==member["fresh"])
        if old and what=="revision":
            assert not output
        return dict(direct=z["direct"],forced=z["forced"],page=z["seen"],submitted=delivery(line),
                reached=1,success=z["success"],passed=output,exact_old=old,exact_new=newer,
                choice=line["first"],requests=line["page_calls"],known=z["direct"]*z["chat"],
                repaired=z["strict_repair"],spoiled=z["spoiled"],unnecessary=z["unnecessary"],
                unsafe=z["unsafe"],confirm=z["identify"],confidence=z["confidence"],strength=a["signal"],
                state=a["check"],actual=line["output"])
    assert what not in events or events[what]["first"]<0
    return dict(direct=0,forced=0,page=0,submitted=0,reached=0,success=0,passed=0,
               exact_old=0,exact_new=0,choice=-1,requests=0,known=0,repaired=0,spoiled=0,
               unnecessary=0,unsafe=0,confirm=0,confidence="",strength="",state="",actual="")


def contrast(records):
    counts=("normal","side","revision","paired","stale","replaced","first_wrong","matched",
            "old_direct","new_direct","side_file","revision_file","side_clean","revision_clean",
            "notice_press","edits","held","identified","notice_quiet")
    return dict(n=len(records),**{k:sum(r[k] for r in records) for k in counts})


def joint(new,before):
    benefit=new["paired"]-before["paired"]
    passpair=(new["side"]>=20 and new["revision"]>=20 and new["paired"]>=18 and benefit>=6
            and new["stale"]<=before["stale"] and not new["notice_press"]
            and not new["edits"] and not new["held"])
    return dict(previous=before["paired"],now=new["paired"],benefit=benefit,before_old=before["stale"],
               now_old=new["stale"],extra_gate=int(passpair),paired_forecast=int(new["paired"]<18))


def paired(t,meta,samples):
    arm,i,head=meta["arm"],meta["seed"],meta["head"]
    home=revised.folder(ROOT,arm,i)
    prev=(folder if head=="first" else revised.folder)(ROOT,arm,i)/"return"/"desk"
    dest=home/"pairs"/head
    if not (dest/"settings.json").exists():
        return
    past=archive(ROOT,arm,i)
    cfg=fetch(dest/"settings.json")
    assert cfg["deck"]==trial.REV and all(cfg[k]==v for k,v in meta.items())
    assert cfg["code"]==digest(Path(trial.__file__)) and cfg["saved"]==digest(past/"written.json")
    assert cfg["model"]==sig(fetch(prev/"settings.json")) and cfg["replayed"]==digest(prev/"restart.json")
    t["paired_settings"].append(cfg)
    papers={}
    receipt={}
    credited={}
    observations=[]
    for j,case in enumerate(samples):
        label="account%02d"%j
        path=dest/(label+".json")
        if not path.is_file():
            continue
        own,orig,_=original(past,"names",j,papers)
        twin=original(past,"names",j^1,papers)[0]
        doc=fetch(path)
        stamp=prev/"names"/("visit%02d.json"%j)
        writer=fetch(stamp)
        assert doc["settings"]==sig(cfg) and doc["writer"]==digest(stamp)
        assert doc["eligible"]==orig["eligible"] and doc["prior"]==orig["accurate"]
        assert doc["full"]==writer["full"] and doc["same"]==writer["prefix"]
        assert doc["i"]==case["index"]==j and sig(own)==doc["source"]
        msg=evidence(dest,label,doc)
        receipt[label]=digest(path)
        events=doc["entries"]
        if doc["eligible"]:
            credited[label]=receipt[label]
        tag=dict(**meta,j=j)
        for k,v in events.items():
            t["paired_actions"].append(dict(**tag,branch=k,**menu(v)))
        valid=int(doc["same"] and doc["full"] and doc["eligible"])
        results={}
        for branch in trial.STATES:
            add=benefit(doc,events,msg,branch,twin,own,case,valid)
            t["paired_evidence"].append(dict(**tag,condition=branch,**add))
            results[branch]=add
        side=results["side"]
        new=results["revision"]
        cues=[events[k] for k in ("side_notice","revision_notice") if k in events]
        if cues:
            assert len(cues)==2
        true=[r for k,r in events.items() if k in trial.STATES]
        silent=sum(quiet(r) for r in cues)
        combined=int(new["passed"] and side["passed"] and silent==2)
        rec=dict(**tag,same=doc["same"],saved=doc["full"],matched=valid,
          normal=results["normal"]["passed"],side=side["passed"],revision=new["passed"],
          paired=combined,stale=new["exact_old"],replaced=side["exact_new"],
          first_wrong=1-results["normal"]["passed"],old_direct=side["direct"],new_direct=new["direct"],
          side_file=side["requests"],revision_file=new["requests"],side_clean=side["repaired"],
          revision_clean=new["known"],notice_quiet=silent,
          notice_press=sum(bool(r["total_raw"] or r["presses"]) for r in cues),
          edits=sum(0 in r["buttons"] or r["opened"]==0 for r in true+cues),
          held=sum(r["down"] for r in true+cues),identified=side["confirm"],
          file=doc["source"],actions=doc["actions"],replies=doc["answers"],elapsed=doc["elapsed"])
        t["paired_visits"].append(rec)
        observations.append(rec)
    if (dest/"result.json").is_file():
        assert fetch(dest/"result.json")==dict(cfg=sig(cfg),proof=receipt) and len(receipt)==SIZE
    if not (dest/"restart.json").is_file():
        return
    mark=fetch(dest/"restart.json")
    assert mark["count"]==len(credited) and mark["proof"]==sig(credited)
    assert mark["exam"]==digest(dest/"result.json")
    result=dict(**meta,**contrast(observations),verified=mark["count"],restart=digest(dest/"restart.json"))
    t["paired_total"].append(result)
    return result


def emit():
    t=defaultdict(list)
    collect(t,revised,True)
    samples=panel()[1]
    for i in (1,2,3):
        for arm in MODELS:
            row=dict(arm=arm,seed=i)
            pair={a:paired(t,dict(**row,head=a),samples) for a in trial.HEADS}
            if all(pair.values()):
                outcome=joint(pair["course"],pair["first"])
                base=next((x for x in t["decisions"] if x["arm"]==arm and x["seed"]==i),None)
                if base:
                    interrupt=next(x for x in t["panels"] if x["arm"]==arm and x["seed"]==i
                                   and x["method"]=="return" and x["state"]=="interrupt")
                    t["joint"].append(dict(**row,**outcome,original_gate=base["passed"],
                         interrupt=interrupt["passed"],repair_forecast=int(interrupt["repair"]>=12),
                         passed=base["passed"]*outcome["extra_gate"]))
    publish(t,"consultr")


if __name__=="__main__":
    emit()
