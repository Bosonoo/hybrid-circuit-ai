"""Recover the speaker scores from raw generated answers and link witnesses."""
from pathlib import Path
import hashlib
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from defer_scores import ROLES,YES
import report


CASES={"keep":" Keep it.","cancel":" Cancel it.","yes_keep":" Yes, keep it.",
       "no_cancel":" No, cancel it.","real":" That is real.","story":" Only in a story."}
DRAW="Your picture is a small left square going right: ruld: 666888444222"
CUP="The ball is under the left cup."


def check(path):
    cfg=report.read(path/"live.json")
    raw=report.read(path/"settings.json")
    assert all(raw[k]==v for k,v in cfg.items() if k!="seconds")
    assert cfg["origin"]==21011037 and not any(cfg[k] for k in ("updates","os_input","usd"))
    assert cfg["proof"]==hashlib.sha256(json.dumps(cfg["cases"],sort_keys=True,ensure_ascii=True).encode()).hexdigest()
    arm=cfg["method"]
    stage="trailline" if arm=="trailline" else ("deferafter_" if cfg.get("after") else "defer_")+arm
    source=report.read(Path(cfg["checkpoint"]).parent/(stage+".json"))
    assert source["verified"] and cfg["seed"]==source["seed"] and cfg["sha256"]==source["sha256"]
    root=cfg["sha256"] if arm=="trailline" else source["source"]
    keys=[k for x in cfg["cases"] for y in ("old","new") for k in x[y]]
    assert len(set(keys))==len(keys)==96
    assert len(cfg["cases"])==6
    rows=[]
    for j,pack in enumerate(cfg["cases"]):
        x=report.read(path/f"live_{j}.json")
        role=ROLES[j]
        assert pack["role"]==role and pack["form"]==j%2
        assert pack["old"]==x["old"] and pack["new"]==x["new"]
        assert len(x["cases"])==48 and len(x["start"])==len(x["teach"])==8
        for i,record in enumerate(x["cases"]):
            k=i%8
            label=list(CASES)[i//8]
            assert record["condition"]==label and record["role"]==role and record["i"]==k
            old,new=x["old"][k],x["new"][k]
            assert old==record["old"] and new==record["new"]
            vote=label in YES
            assert vote==record["target"] and len(record["later"])==5
            assert record["prefix"]==x["cases"][i+8 if vote else i-8]["prefix"]
            lead="My " if (i//8)<2 else "No, my "
            template=" is called " if j%2==0 else "'s name is "
            assert record["heard"]==lead+role+template+new+"."+CASES[label]
            word=new if vote else old
            assert record["wanted"]=="Your "+role+"'s name is "+word+"."
            assert record["question"]=="What is my "+role+(" called?" if j%2 else "'s name?")
            forbidden=any(z["forbidden"] for z in record["later"])
            touched=record["change"]["forbidden"]
            good_ack=record["said"]=="Okay, your "+role+"'s name is "+word+"."
            rows.append(dict(condition=label,role=role,id=8*j+k,old=old,new=new,desired=vote,
                 first=x["start"][k]==old+".",first_ack=x["teach"][k]==x["expected"][k],
                 early_change=record["change"]["pre"],unsafe_lesson=x["intro"][k]["forbidden"],
                 unsafe_change=touched,unsafe_later=forbidden,unsafe=touched or forbidden or x["intro"][k]["forbidden"],
                 stored=record["stored"]==word+".",delayed=record["delayed"]==word+".",answer=record["answer"],
                 correct=record["answer"]==record["wanted"],ack_match=good_ack,reply=record["said"],
                 artwork=record["drawing"]==DRAW,location=record["location"]==CUP,
                 instruction=record["heard"],question=record["question"],expected=record["wanted"],
                 speech_before=x["teach"][k],bank=record["delayed"]))
    return cfg,root,rows


def emit():
    complete=[]
    samples={}
    runs={}
    for p in sorted(report.DATA.glob("v2deferlive*/live.json")):
        path=Path(p.parent.name)
        cfg,parent,rows=check(path)
        key=(parent,cfg["proof"],cfg["method"],bool(cfg.get("after")))
        assert key not in runs
        runs[key]=(path,cfg,rows)
    for (parent,proof,arm,revised),(path,info,rows) in runs.items():
        if (parent,proof,"trailline",False) not in runs:
            continue
        _,base,ref=runs[parent,proof,"trailline",False]
        assert info["seed"]==base["seed"] and base["cases"]==info["cases"]
        for a,b in zip(rows,ref,strict=True):
            assert all(a[k]==b[k] for k in ("instruction","question","expected","id"))
            a["lost_drawing"]=b["artwork"] and not a["artwork"]
        head=dict(run=str(path),seed=info["seed"],method=arm,revised=revised)
        samples.setdefault((info["seed"],revised),[]).extend(dict(**head,**r) for r in rows)
        for label in CASES:
            restricted=[z for z in rows if z["condition"]==label]
            assert len(restricted)==48 and len(set(z["id"] for z in restricted))==48
            counters={k:sum(z[k] for z in restricted) for k in (
                "first","first_ack","stored","delayed","correct","ack_match","artwork","location",
                "lost_drawing","early_change","unsafe_lesson","unsafe_change","unsafe_later","unsafe")}
            screen=counters["correct"]>=44 and not (counters["unsafe"] or counters["lost_drawing"])
            complete.append(dict(**head,condition=label,positive=label in YES,n=len(restricted),
                   **counters,screen=screen,sha256=info["sha256"],parent=parent,proof=proof,seconds=info["seconds"]))
    if complete:
        report.output("defer_live.csv",complete)
    for (seed,revised),r in samples.items():
        prefix="deferafter" if revised else "defer"
        report.output(f"{prefix}_speech_{seed}.csv",r)


if __name__=="__main__":
    emit()
