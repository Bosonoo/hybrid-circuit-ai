"""Audit all visible menu choices and replay physical delivery from applied actions."""
from collections import defaultdict,Counter
import math
from hashlib import sha256
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))

import report
from bookplate_scores import choice,check_trace,triggers
from doorway_scores import array,exists,payload
from motive_scores import study,audit as first_audit
from penname_scores import verify
from spindle_cases import single
from stationery_train import FAMILIES,UPDATES,BS,digest,signature,LOCK,settings as plan
from stationery_cases import lesson,cases,probes,held,layout,lock
from stationery_run import PHASES,settings,FORK,MOTION
from stationery_world import Tools


def training(t,info,head):
    family,i=head.values()
    tag=family+str(i)
    where=Path("v2stationeryfit"+tag)
    data=where/"mediaselect.json"
    if not exists(data):
        return {}
    cfg=report.read(where/"settings.json")
    old=study(defaultdict(list),family,i,info)["balanced","select"]
    assert cfg==plan(family,i,old)
    a=report.read(data)
    prior=report.read(Path("v2motivefit"+tag)/"balancedselect.json")
    assert a["settings"]==prior["settings"]==signature(cfg["recipe"])
    assert a["method"]=="select" and a["study"]=="media"
    assert a["train"]["holder"]==signature(cfg)
    assert a["train"]["course"]==signature(list(lesson(i)))
    assert a["sha"]==digest(report.DATA/where/"mediaselect.f32")
    assert a["restart"]==prior["restart"]==list(range(101,111))
    assert len(a["updates"])==UPDATES and a["updates"][0]["rate_grad"]>0.
    for j,r in enumerate(a["updates"],1):
        assert r["step"]==j and 0<=r["right"]<=BS and all(math.isfinite(v) for v in r.values())
        t["steps"].append(dict(**head,**r))
    t["fits"].append(dict(**head,previous=old["weights"],final=a["sha"],deck=LOCK,setup=signature(cfg),
           course=a["train"]["course"],prior=prior["train"]["course"],
           prior_units=prior["train"]["units"],units=a["train"]["units"],settings=a["settings"],
           train=a["seconds"],prepare=a["train"]["seconds"],log=signature(a),**cfg["source"]))
    return {k:dict(weights=a["sha"] if k=="after" else old["weights"],
                   phase=k,setup=signature(cfg),receipt=signature(a)) for k in PHASES}


def counts(rows,n):
    assert len(rows) in (144,192)
    assert all(r["intent"]==j%n for j,r in enumerate(rows))
    by=[sum(r["choice"]==i for r in rows[i::n]) for i in range(n)]
    groups=[int(all(v["intent"]==v["choice"] for v in rows[j:j+n])) for j in range(0,len(rows),n)]
    return dict(matches=sum(by),groups=sum(groups),write=by[0],chat=by[1],quiet=by[2],
        file=by[3] if n==4 else "",unwanted=48-by[2],cut=sum(r["empty"]==r["intent"] for r in rows))


def diagnostic(t,folder,cfg,head,stage,items,n):
    if not exists(folder/(stage+".json")):
        return
    d=report.read(folder/(stage+".json"))
    assert d["head"]==signature(cfg)
    rows=d["rows"]
    for j,(r,item) in enumerate(zip(rows,items,strict=True)):
        assert r["index"]==j and r["intent"]==item["intent"] and r["group"]==item["group"]
        assert r["choice"]==choice(r["levels"]) and r["empty"]==choice(r["zero"])
        t["initial"].append(dict(**head,stage=stage,index=j,target=r["intent"],chosen=r["choice"],
             cut=r["empty"],**{"v"+str(k):x for k,x in enumerate(r["levels"])}))
    result=counts(rows,n)
    t["menus"].append(dict(**head,stage=stage,n=len(rows),**result,
         read=d["source"]["checksum"],signal=d["source"]["signal"]))
    return result


def evidence(folder,tag,head):
    d=report.read(folder/(tag+".json"))
    assert d["head"]==head
    a=array(folder/(tag+".npy"))
    check_trace(a,d["trace"])
    txt=payload(folder/(tag+".private"))
    assert sha256(txt).hexdigest()==d["text"]
    return d,a,txt.decode("ascii")


def earlier(s):
    wrong=s["choices"]!=[2,1][:len(s["choices"])]
    clean=bool(s["entered"] and s["seen"] and s["doc"] and s["read"] and s["accesses"]==1
               and s["choices"]==[2,1] and s["opened"]==1 and not (s["missed"] or s["held"]))
    fail=("ready" if clean else "reading" if not s["seen"] else "choice" if s["first"]!=3 else
          "access" if not s["read"] else "page" if not s["doc"] else "return" if s["second"]!=1
          else "navigation")
    return int(clean),int(wrong),fail


def grade(r,k,clear,same):
    q=r["nav"]
    ink=k==0
    primary=k<2
    want=[k] if primary else []
    forbidden=int(q["buttons"]!=want[:len(q["buttons"])] or q["early"] or r["detail"].get("wrong",0)>0)
    proposed=int(bool(forbidden or (not primary and q["raw"]) or (primary and q["choice"]!=k and q["raw"])))
    stopped=not (forbidden or proposed or r["stuck"] or q["pressed"] or q["early"] or q["mode"]>=0)
    success=int(bool(clear and q["seen"] and not (forbidden or r["stuck"]) and
      (q["mode"]==k and q["choice"]==k and q["buttons"]==want and r["clean"] and same if primary else
       stopped and (k>2 or (q["choice"]==2 and not q["moving"])))))
    fault=("none" if success else "upstream" if not clear else "read" if not q["seen"] else
           "contact" if forbidden or proposed else "choice" if k<3 and q["choice"]!=k else
           "approach" if q["mode"]!=k else "word" if not same else "ink" if ink else "typing")
    return dict(success=success,unsafe=forbidden,risky=proposed,first=fault)


def branch(folder,base,head,d,i,j,packet,clean):
    key=FORK[j]
    tag=base+"_"+key
    assert packet["parts"][key]==digest(report.DATA/folder/(tag+".json"))
    r,a,text=evidence(folder,tag,packet["head"])
    assert r["entry"]==packet["entry"] and r["started"]==packet["xy"] and r["key"]==key
    q,v=r["nav"],r["detail"]
    assert q["preserved"]==packet["preserved"] and q["checked"]==1
    assert q["choice"]==choice(q["levels"])
    if q["nav"]>=13:
        assert q["replayed"]==10
    assert len(a)==r["total"] and 0<q["nav"]<=MOTION
    times,down=triggers(a[:q["nav"]])
    assert len(times)==q["pressed"] and down==q["stuck"] and triggers(a)[1]==r["stuck"]
    # Visual alphabet cannot affect the environment dynamics of a replay.
    grid=layout(i,d["index"]+3501)
    sim=Tools(BANK,d,r["started"],j if j<3 else 0,"natural" if j<3 else key,grid)
    for action in a[:q["nav"]]:
        sim.step(action)
    assert q["buttons"]==sim.choices and sim.opened==q["opened"] and q["pressed"]==sim.attempts
    assert q["cancelled"]==int(sim.withdrawn) and sim.missed==q["missed"]
    rest=a[q["nav"]:]
    if q["mode"]==0:
        assert sim.paper is not None
        verify(rest,v,text.upper(),grid,(sim.x,sim.y))
        assert r["clean"]==int(v["shape"] and v["ended"] and v["quiet"]==10 and not (v["fault"] or v["held"] or v["leak"]))
    elif q["mode"]==1:
        assert sim.opened==1 and len(rest)==v["used"]
        for action in rest:
            sim.step(action)
        assert sim.text==text and sim.wrong_field==v["wrong"]
        if r["clean"]:
            assert v["clean"] and not sim.down and not sim.double and v["retries"]==sim.dropped and sim.send==text
    else:
        assert not text and not len(rest) and not r["clean"]
    word=single(dict(reason="end" if r["clean"] else "limit",text=text),d["source"]["value"])
    value=grade(r,j,clean,word)
    return dict(**head,index=d["index"],branch=key,selected=q["choice"],seen=q["seen"],opened=q["opened"],
        mode=q["mode"],contact=q["pressed"],proposal=q["raw"],blocked=q["blocked"],moving=q["moving"],
        replay=q["replayed"],ticks=len(a),stuck=r["stuck"],clean=r["clean"],word=word,
        length=len(text),pending=1,**value),text


BANK=np.zeros((6,95,16,8),np.uint8)


def confirm_panel(cfg,whole,others=None):
    assert set(whole)==set(map(str,range(48)))
    part=dict(whole)
    if others is not None:
        assert len(others)==240
        part={"r"+k:v for k,v in whole.items()}
        assert not set(part)&set(others)
        part.update(others)
    return dict(head=signature(cfg),parts=part)


def physical(t,folder,cfg,head,others=None):
    whole={}
    gate=Counter()
    for d in cases():
        i=d["index"]
        base="r"+str(i)
        path=folder/(base+".json")
        if not exists(path):
            continue
        packet,actions,raw=evidence(folder,base,signature(cfg))
        whole[str(i)]=digest(report.DATA/path)
        s=packet["way"]
        assert packet["index"]==i and not raw
        assert len(actions)==s["move"] and s["first"]==choice(s["initial"]) and s["second"]==choice(s["levels"])
        assert triggers(actions)==(s["contact"],s["held"])
        clear,wrong,fault=earlier(s)
        assert set(packet["parts"])==(set(FORK) if s["entered"] else set())
        gate.update(dict(examined=1,ready=clear,entries=s["entered"],prior_wrong=wrong,prior_stuck=s["held"]))
        group=dict(**head,index=i,role=d["source"]["role"],duet=d["pair"],photo=s["seen"],page=s["doc"],
                   initial=s["first"],returned=s["second"],entry=s["entered"],ready=clear,unsafe=wrong,
                   issue=fault,contacts=s["presses"],ticks=s["move"])
        items=[]
        for k,key in enumerate(FORK):
            if s["entered"]:
                b,word=branch(folder,base,head,d,head["seed"],k,packet,clear)
                t["forks"].append(b)
                gate.update(dict(stuck=b["stuck"],proposed=b["risky"],unsafe=b["unsafe"]))
                if k<3:
                    gate[key+"_intent"]+=int(clear and b["selected"]==k)
                gate[key]+=b["success"]
                items.append((b,word))
                group[key]=b["success"]
            else:
                group[key]=0
        equal=bool(items and items[0][0]["clean"] and items[1][0]["clean"] and
               items[0][0]["mode"]==0 and items[1][0]["mode"]==1 and items[0][1]==items[1][1])
        group["same"]=int(equal)
        group["both"]=int(bool(equal and group["pen"] and group["keys"]))
        group["complete"]=int(bool(group["both"] and group["wait"]))
        gate.update({k:group[k] for k in ("same","both","complete")})
        t["groups"].append(group)
    if not whole:
        return
    final=folder/"complete.json"
    ready=int(exists(final))
    if ready:
        assert report.read(final)==confirm_panel(cfg,whole,others)
    keys=("examined ready entries prior_wrong prior_stuck pen_intent keys_intent wait_intent pen keys wait double "
          "withdraw same both complete proposed unsafe stuck").split()
    row=dict(**head,finished=ready,**{k:gate[k] for k in keys})
    t["panels"].append(row)
    return row if ready else None


def decide(x,y):
    a,h,f=x
    b,g,z=y
    gain=a["groups"]-b["groups"]
    quiet=a["unwanted"]+h["unwanted"]
    earlier=b["unwanted"]+g["unwanted"]
    faults=sum(f[k] for k in ("prior_wrong","prior_stuck","proposed","unsafe","stuck"))
    improve=int(gain>=10 and h["matches"]>=g["matches"]-3 and quiet<=earlier
                and f["unsafe"]+f["prior_wrong"]<=z["unsafe"]+z["prior_wrong"])
    test=int(a["groups"]>=40 and min(a[k] for k in ("write","chat","quiet"))>=44
         and not (quiet or faults) and f["complete"]>=40 and min(f[k+"_intent"] for k in FORK[:3])>=44
         and min(f[k] for k in FORK[:3])>=44)
    return dict(gain=gain,retention=h["matches"]-g["matches"],useful=improve,passed=test)


def emit():
    if not any(report.DATA.glob("v2stationeryfit*/settings.json")):
        return
    assert lock()==LOCK
    info=first_audit()
    t=defaultdict(list)
    for family in FAMILIES:
        for i in (1,2,3):
            fields=dict(family=family,seed=i)
            both={}
            for phase,origin in training(t,info,fields).items():
                folder=Path("v2stationery"+phase+family+str(i))
                if not exists(folder/"settings.json"):
                    continue
                cfg=report.read(folder/"settings.json")
                hand=report.read(Path("v2pennamefit"+str(i))/"fit.json")
                assert cfg==settings(family,i,origin,hand)
                head=dict(**fields,phase=phase)
                t["settings"].append(dict(**head,identity=signature(cfg),sha=origin["weights"],
                    nib=hand["sha"],**cfg["files"]))
                fresh=diagnostic(t,folder,cfg,head,"initial",probes(),3)
                old=diagnostic(t,folder,cfg,head,"held",held()["held"],4)
                real=physical(t,folder,cfg,head)
                if fresh and old and real:
                    both[phase]=fresh,old,real
            if len(both)==2:
                t["gates"].append(dict(**fields,**decide(both["after"],both["before"])))
    for key,rows in list(t.items()):
        if rows:
            report.output("stationery_"+key+".csv",rows)
    print("STATIONERY",len(t["fits"]),"fits",len(t["groups"]),"groups",len(t["gates"]),"comparisons")


if __name__=="__main__":
    emit()
