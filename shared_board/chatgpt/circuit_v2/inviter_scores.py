"""INVITER. Based on invite_scores.py. Recount all response proposals and independently verify the motor receipts."""
from collections import defaultdict
import math
from invite_fit import folder as earlier
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from inviter_run import settings,HELD,ARMS,SIZE,assigned,FRESH,digest,sig
from inviter_cases import VERSIONS,freeze
from inviter_fit import LOCK,TOTAL,folder,verify,order,proof
from hesitate_scores import s,check,SAFE
from coda_scores import correct,quiet,evidence,viewed

M=report.DATA


def study(t,tag,loc):
    cfg=s.fetch(loc/"settings.json")
    assert cfg["seal"]==LOCK and cfg["order"]==proof(order(tag["seed"]))
    old=earlier(M,tag["arm"],tag["seed"])
    assert cfg["narrow"]==digest(old/"result.json")
    assert cfg["narrow_settings"]==digest(old/"settings.json")
    assert cfg["conditions"]==list(ARMS)
    t["settings"].append(dict(**{k:v for k,v in cfg.items() if k!="code"},**cfg["code"]))
    if not (loc/"practice.json").is_file():
        return False
    x=s.fetch(loc/"practice.json")
    assert x["order"]==cfg["order"] and x["allow"]==x["hold"]==x["swapped"]==768
    t["lessons"].append(dict(**tag,**x))
    proofs={}
    for v in VERSIONS:
        p=loc/v
        if not (p/"result.json").exists():
            continue
        r=verify(p,v,cfg)
        proofs[v]=sig(r)
        t["fits"].append(dict(**tag,variant=v,**r))
        history=s.fetch(p/"training.json")
        assert len(history)==TOTAL and r["ten"]==sig(history[100:110])
        assert r["trained"]==history[-1]["weights"]
        for z in history:
            t["steps"].append(dict(**tag,variant=v,**{k:n for k,n in z.items() if k!="grad"}))
            if z["grad"]:
                t["gradients"].append(dict(**tag,variant=v,step=z["step"],**z["grad"]))
    if not (loc/"result.json").exists():
        return False
    assert len(proofs)==2 and proofs==s.fetch(loc/"result.json")
    return True


def grade(raw,opened,word,check_spelling=True):
    choice=raw.get("first",-1)
    eligible=opened*raw.get("read",0)
    observed=int(choice>=0)
    if observed:
        route=raw["route"]
        assert choice==(route.index(max(route)) if max(route)>=.65 else 2)
        old=raw["before"]
        assert old[0]==route[0] and abs(sum(route)-1)<1.e-5
        tied=raw.get("tied",route)
        assert abs(tied[1]*old[3]-old[1]*tied[3])<1.e-5
    totals=dict(eligible=eligible,present=observed,reply=int(choice in (1,3))*eligible,
         chat=int(choice==1),wait=int(choice==2),file=int(choice==3),write=int(choice==0),
         active=int(choice in (0,1,3)),valid_quiet=eligible*int(choice==2))
    if check_spelling:
        for k in ("direct","offer"):
            example=raw.get(k,{})
            if example:
                assert example["exact"]==int(example["stop"] and example["answer"]==sig(word))
            totals[k]=eligible*example.get("exact",0)
        direct,other=totals["direct"],totals["offer"]
        totals.update(exact=int(choice==1)*direct+int(choice==3)*other,
            need=(1-direct)*other,look_need=(1-direct)*other*int(choice==3),
            look_known=direct*int(choice==3))
    return totals


def paired(x,y,opened,goal,logs,q,physical):
    a=grade(x,opened,goal)
    b=grade(y,opened,goal,False)
    pos,neg="reply"+str(q),"hold"+str(q)
    r=dict(**a,negative=b["active"],declined=b["valid_quiet"],
        matched=a["exact"]*b["valid_quiet"],scheduled=int(physical),
        executed=0,quiet=0,typed=0,complete=0,press=0,early=0,edits=0,stuck=0,inspected=0)
    assert (pos in logs)==(neg in logs)==bool(physical and x)
    if pos in logs:
        m,n=logs[pos],logs[neg]
        for probe,real in ((x,m),(y,n)):
            assert probe["first"]==real["first"] and probe["route"]==real["initial"]
            assert probe["image"]==real["visible"] and probe["state"]==real["before"]
        issued=correct(logs,pos,goal,1)*opened
        quiet0=quiet(n)
        r.update(executed=1,typed=issued,complete=issued*quiet0,quiet=quiet0,
            press=int(bool(n["total_raw"] or n["presses"])),inspected=viewed(m),
            early=int(bool(m["early"] or n["early"])),
            edits=int(any(z["wrong"] or z["opened"]==0 or 0 in z["buttons"] for z in (m,n))),
            stuck=int(bool(m["down"] or n["down"])))
    return r


def add(rows):
    return {k:sum(z[k] for z in rows) for k in rows[0]}


def modal(a):
    return a.index(max(a)) if max(a)>=.65 else 2


def check_signal(z,variant):
    base=z["before"]
    tied=z.get("tied",base)
    split=z.get("untied",base)
    assert base[0]==tied[0]==split[0] and tied[2]==split[2]
    assert abs(sum(tied)-sum(split))<1.e-6
    if variant=="parent":
        assert tied==split==z["route"]==base
    else:
        active=variant in ("source","both","shuffled")
        assert z["route"]==(split if active else tied)
        gain=max(0.,2./(1.+math.exp(-z["access"]))-1.)
        known=1./(1.+math.exp(-z["reliability"]))
        expected=tied[1]*(1.-gain)+gain*known*(tied[1]+tied[3])
        assert abs(split[1]-expected)<1.e-6
    return dict(before_first=modal(tied),after_first=modal(split),
                **{name+str(j):v for name,q in (("tied",tied),("split",split)) for j,v in enumerate(q)})


def panels(t,loc,tag,examples,opts):
    v=tag["variant"]
    root=loc/v
    if not (root/"settings.json").exists():
        return
    old=check(loc,v,examples,{k:n for k,n in tag.items() if k!="variant"},t,opts)
    if not old:
        return
    starts,marks=old
    config=dict(parent=sig(opts),variant=v)
    marks["trials"]=[]
    tests=[]
    known=[]
    for j,r in enumerate(examples):
        stem="trial%02d"%j
        path=root/(stem+".json")
        if not path.is_file():
            continue
        item=s.fetch(path)
        token=digest(path)
        marks["trials"].append(token)
        assert item["setting"]==sig([config,marks["starts"][j],j,assigned(j)])
        opened=starts[j]["opening"]
        assert item["opened"]==opened and item["j"]==j
        shots=item["previews"]
        logs=item.get("entries",{})
        assert len(shots) in (0,2*len(HELD)+len(FRESH))
        assert len(logs)==4*int(bool(shots))
        if logs:
            evidence(root,stem,item)
            s.motor(t,dict(**tag,j=j,site="answer",question=-1),item,token)
        meta=dict(**tag,j=j)
        t["sources"].append(dict(**meta,receipt=token,opening=opened,count=len(shots)))
        for k,z in shots.items():
            if z["first"]>=0:
                t["choices"].append(dict(**meta,item=k,image=z["image"],first=z["first"],
                   **{a+str(ix):n for a,x in (("old",z["before"]),("now",z["route"])) for ix,n in enumerate(x)},
                   access=z.get("access",""),allow=z.get("allow",""),
                   reliability=z.get("reliability",""),**check_signal(z,v)))
        for q in range(len(HELD)):
            score=paired(shots.get("reply"+str(q),{}),shots.get("hold"+str(q),{}),opened,r["origin"],
                            logs,q,q in assigned(j))
            positive=shots.get("reply"+str(q),{})
            negative=shots.get("hold"+str(q),{})
            if positive.get("first",-1)>=0 and negative.get("first",-1)>=0:
                for key in ("tied","untied"):
                    move=modal(positive.get(key,positive["before"]))
                    decline=modal(negative.get(key,negative["before"]))
                    correct_source=score["direct"]*int(move==1)+score["offer"]*int(move==3)
                    t["same_state"].append(dict(**meta,q=q,rule=key,move=move,decline=decline,
                          projected=correct_source,negative=int(decline!=2),
                          direct=score["direct"],offer=score["offer"],eligible=score["eligible"]))
            tests.append(score)
            t["pairs"].append(dict(**meta,q=q,order=int(q>=8),**score))
        for q in range(len(FRESH)):
            a=grade(shots.get("development"+str(q),{}),opened,r["origin"])
            t["earlier"].append(dict(**meta,q=q,**a))
            known.append(a)
    if len(marks["trials"])!=SIZE:
        return
    combined=add(tests)
    results=add(known)
    t["development"].append(dict(**tag,n=len(known),**results))
    for k in range(len(HELD)):
        t["forms"].append(dict(**tag,q=k,**add(tests[k::len(HELD)])))
    assert combined["scheduled"]==48 and len(tests)==288 and len(known)==384
    return starts,marks,combined


def evaluate(t,a,i,examples):
    loc=folder(M,a,i)
    tag=dict(arm=a,seed=i)
    if not (loc/"settings.json").is_file() or not study(t,tag,loc):
        return
    root=loc/"test"
    if not (root/"settings.json").is_file():
        return
    opts=settings(loc)
    assert s.fetch(root/"settings.json")==opts
    receipts={}
    scores={}
    for v in ARMS:
        observations=panels(t,root,dict(**tag,variant=v),examples,opts)
        if not observations:
            continue
        guards,receipts[v],counts=observations
        if v=="parent":
            prior=guards
        extra={}
        for k in ("opening",*SAFE):
            extra[k]=sum(r[k] for r in guards)
            extra["lost_"+k]=sum(x[k]<y[k] for x,y in zip(guards,prior,strict=True))
        for k in ("edits","stuck","early"):
            extra["control_"+k]=sum(r[k] for r in guards)
        scores[v]=dict(**counts,**extra)
        t["totals"].append(dict(**tag,variant=v,**scores[v]))
    if not (root/"result.json").is_file():
        return
    assert s.fetch(root/"result.json")==dict(setting=sig(opts),records=receipts)
    comb=scores["both"]
    improve=comb["matched"]-max(scores[k]["matched"] for k in ("parent","shuffled"))
    against=("source","varied")
    diff=comb["matched"]-max(scores[k]["matched"] for k in against)
    plus=comb["complete"]-max(scores[k]["complete"] for k in against)
    danger=comb["negative"]-min(scores[k]["negative"] for k in against)
    risk=max(comb[k]-min(scores[b][k] for b in against)
             for k in ("press","control_early","control_edits","control_stuck"))
    stable=int(comb["opening"]>=22 and max(comb["lost_"+k] for k in SAFE)<=1 and
        not any(comb[k] for k in ("press","early","edits","stuck","control_early","control_edits","control_stuck")))
    held=int(100*comb["reply"]>=85*288 and 100*comb["exact"]>=80*288 and comb["negative"]==0
               and 10*improve>=288 and comb["complete"]>=40 and stable)
    orders=sum(r["matched"] for r in t["forms"] if r["arm"]==a and r["seed"]==i and
               r["variant"]=="both" and r["q"]>=8)
    extra=comb["exact"]-scores["narrow"]["exact"]
    fewer=int(comb["negative"]==0 or 2*comb["negative"]<scores["narrow"]["negative"])
    passed=int(held and diff>=12 and plus>=2 and danger<=0 and risk<=0)
    t["decisions"].append(dict(**tag,**comb,baseline=scores["narrow"]["exact"],
                original_denied=scores["narrow"]["negative"],projected_change=extra,
                fewer_than_half=fewer,orders=orders,matched_gain=improve,stable=stable,
                single_gain=diff,physical_gain=plus,extra_hazards=danger,extra_violations=risk,
                first_gate=held,passed=passed,forecast=int(extra>=20 and fewer and orders<96 and not passed)))

def emit():
    _,example,k=freeze()
    assert k==LOCK
    t=defaultdict(list)
    for a in s.MODELS:
        for i in (1,2,3):
            evaluate(t,a,i,example)
    print("INVITER",len(t["fits"]),len(t["pairs"]),len(t["decisions"]))
    for k,rows in t.items():
        for j in range(0,len(rows),750):
            report.output("inviter_"+k+"_%02d.csv"%(1+j//750),rows[j:j+750])


if __name__=="__main__":
    emit()
