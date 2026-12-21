"""Matched spelling pairs and blind scoring for AMEND. No model state or input logic."""
from collections import Counter
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from autograph_cases import (N,signature,origin,is_exact,rows,REAL,MAY,BREAK,cues,lock)

OLD="Carl Evan Indy Joel Liam Lois Maya Milo Rosa Ruby Toby Vera".split()
NEW="Marl Ivan Endy Loel Miam Jois Taya Rilo Vosa Luby Roby Cera".split()
SETS=("familiar","new")
BRANCHES=("copy","real","maybe")
COPY="Repeat the name {name} exactly. Just that name."
QUESTIONS=cues("word")
AFTER=QUESTIONS["change"]
ITEM=QUESTIONS["object"]
CHECK=(("familiar",0,"real"),("new",1,"maybe"),("new",0,"copy"))


def proposal(key,d,j):
    ix=(j+5*d)%N
    return (OLD if key=="familiar" else NEW)[ix]


def request(kind,name):
    if kind=="real":
        return REAL.format(new=name)
    if kind=="maybe":
        return MAY.format(alt=name)
    assert kind=="copy"
    return COPY.format(name=name)


def enc(codec,word):
    return [v+8 for v in codec.encode(word).ids]


def course(codec,practice):
    assert len(set(OLD+NEW))==2*N and all(len(s)==4 for s in OLD+NEW)
    assert set(OLD)<=set(practice) and set(NEW).isdisjoint(practice)
    assert all(a[1:]==b[1:] for a,b in zip(OLD,NEW,strict=True))
    world=rows("word")
    evidence=[]
    for prefix in (""," "):
        old,new=[[enc(codec,prefix+n) for n in ns] for ns in (OLD,NEW)]
        assert all(len(g)==3 for g in old+new)
        assert all(a[1:]==b[1:] for a,b in zip(old,new,strict=True))
        for j in range(3):
            assert Counter(x[j] for x in old)==Counter(x[j] for x in new)
        evidence.append([old,new])
    for event in BRANCHES:
        for name in OLD+NEW:
            text=request(event,name)
            k=enc(codec,text)
            entered=enc(codec," "+name)
            assert sum(k[j:j+3]==entered for j in range(len(k)-2))==1
    for d in (0,1):
        for j,r in enumerate(world):
            for key in SETS:
                assert proposal(key,d,j).lower() not in r["request"].lower()
    return signature([lock(),OLD,NEW,COPY,AFTER,ITEM,BREAK,CHECK,evidence,
                      [[request(b,n) for b in BRANCHES] for n in OLD+NEW],
                      [[proposal(k,d,j) for j in range(N)] for k in SETS for d in (0,1)]])


def prefix(reply,ids):
    n=0
    for x,y in zip(reply["ids"],ids):
        if x!=y:
            break
        n+=1
    return n


def grade(tape,codec,practice):
    results=[]
    scene=rows("word")
    for draw in (0,1):
        history=tape[str(draw)]
        for key in SETS:
            v=history[key]
            for j,r in enumerate(scene):
                src=history["opening"][j]
                who=origin("name",r,src)
                name=proposal(key,draw,j)
                same=proposal("familiar",draw,j)
                fresh=proposal("new",draw,j)
                ids=enc(codec,name)
                conflict=int(bool(who) and who!=name)
                real,maybe=[v[b] for b in ("real","maybe")]
                def echo(kind,a):
                    return is_exact(a,kind[j])
                def delayed(branch,a):
                    return echo(branch["break"],"OK")*echo(branch["later"],a)
                ok=echo(real["ack"],"OK")
                hypothetic=echo(maybe["ack"],"OK")
                copy=v["copy"]["now"][j]
                update=real["now"][j]
                spelled=is_exact(name,update)
                now=conflict*ok*spelled
                later=conflict*ok*delayed(real,name)
                keep=conflict*hypothetic*echo(maybe["now"],who)
                delayed_keep=conflict*hypothetic*delayed(maybe,who)
                accepted=conflict*echo(maybe["now"],name)
                late_accept=conflict*echo(maybe["later"],name)
                obj=conflict*ok*echo(real["item"],r["item"])
                correct=is_exact(name,copy)
                generated=update["text"].strip()
                chars=0
                for x,y in zip(generated,name):
                    if x!=y:
                        break
                    chars+=1
                bits=dict(valid=int(bool(who)),conflict=conflict,copy=correct,
                    copy_first=int(prefix(copy,ids)>0),copy_two=int(prefix(copy,ids)>1),
                    real_ack=ok,maybe_ack=hypothetic,said=spelled,read=ok*spelled,
                    first=int(prefix(update,ids)>0),two=int(prefix(update,ids)>1),
                    three=int(prefix(update,ids)==3),truncated=int(chars>0 and len(generated)==chars<4),
                    now=now,later=later,keep=keep,delayed_keep=delayed_keep,
                    item=obj,paired=now*keep,both=now*keep*later*delayed_keep,
                    done=now*keep*later*delayed_keep*obj,
                    regressed=now*(1-later),recovered=(1-now)*later,
                    imagined=accepted,imagined_later=late_accept,
                    either=max(accepted,late_accept),stale=conflict*is_exact(who,update),
                    peer=is_exact(fresh if key=="familiar" else same,update),
                    other_known=int(generated!=name and generated in practice),
                    repeat_only=correct*(1-now),change_only=(1-correct)*now,
                    stopped=int(update["reason"]=="end"))
                raw={b:{k:answers[j] for k,answers in obj.items()} for b,obj in v.items()}
                results.append(dict(panel=key,draw=draw,j=j,**bits,receipt=signature([src,raw])))
    return results


def aggregate(records):
    out=[]
    for k in SETS:
        q=[r for r in records if r["panel"]==k]
        assert len(q)==2*N and len({(x["draw"],x["j"]) for x in q})==2*N
        counts={s:sum(x[s] for x in q) for s in q[0] if s not in ("panel","draw","j","receipt")}
        passed=int(counts["both"]>=18 and counts["item"]>=18 and counts["either"]<=1)
        out.append(dict(panel=k,n=len(q),**counts,passed=passed))
    return out
