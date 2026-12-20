"""Verify raw RGB-navigation trials, emitted answers and interventions in isolation."""
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path
import math
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from book_train import signature,digest
from bookplate_cases import (FAMILIES,KINDS,lock,practice,VIEWS,ROLES,
                               displays,sheet,subjects,visits,repeat,PANEL)
from bookplate_train import (LOCK,B,COUNT,N,STEPS,RATE,DECAY,THRESHOLD,source,SCOPE,P,C,POWER)
from bookplate_run import settings,BOUNDS,MOTION,STAGES
from bookplate_match import drafts,plan,statistics,SOURCES
from doorway_scores import exists,payload,array,group_stats,decision
from doorway_run import grade,rating,scene_subset
from spindle_cases import simple,single,words
from daybook_cases import grade_reply


def fits(t,family,seed):
    folder=Path("v2bookplatefit"+family+str(seed))
    if not exists(folder/"settings.json"):
        return {}
    base=report.read(Path("v2spindleafterbare"+family+str(seed))/"settings.json")["origin"]
    cfg=report.read(folder/"settings.json")
    assert cfg["origin"]["language"]==base and cfg["family"]==family and cfg["seed"]==seed
    assert cfg["code"]==source() and cfg["seal"]==LOCK and cfg["course"]==signature(practice(seed))
    assert cfg["added"]==67625 and cfg["extra"]==SCOPE+P*C+1 and tuple(cfg["kinds"])==KINDS
    assert (cfg["batch"],cfg["steps"],cfg["depth"],cfg["limit"])==(B,STEPS,N,COUNT)
    assert (cfg["adam"],cfg["l2"],cfg["clip"],cfg["gain"],cfg["threshold"])==(RATE,DECAY,1.,POWER,THRESHOLD)
    out={}
    meta=dict(family=family,seed=seed)
    record=signature(cfg)
    t["settings"].append(dict(**meta,setup=record,parent=base["sha256"],count=base["count"],
        arm=cfg["added"],extra=cfg["extra"],hand=cfg["origin"]["optics"]["hand"],eye=cfg["origin"]["optics"]["light"],
        cases=LOCK,course=cfg["course"],init=cfg["init"],engine=cfg["engine"],steps=STEPS,batch=B,rate=RATE,
        l2=DECAY,gain=POWER,threshold=THRESHOLD,**cfg["code"]))
    from bookplate_align import ADJUSTED,TRAIN
    aligned=folder/"alignment.json"
    if exists(aligned):
        info=report.read(aligned)
        labels=("0d3b043106a045342eef8bed092df920388077635a281d1bb3a4946a55c751cd",
                "1904e697deecfbcdc6374690c6910a39f976fbcc922f64ce4347e091189dffad",
                "3e2eb128a130ec8738221245e67f66a78653d36ac4b2967e6b89d172ecd08e77")
        assert info["trainer"]==cfg["code"]["bookplate_train"]==TRAIN
        assert info["fix"]==digest(Path(__file__).with_name("bookplate_align.py"))
        assert info["seed"]==seed and info["course"]==cfg["course"] and info["n"]==COUNT
        assert info["labels"]==labels[seed-1] and tuple(info["positions"])==ADJUSTED[seed]
        t["alignment"].append(dict(**meta,fix=info["fix"],proof=signature(info),labels=info["labels"],
            adjusted=len(info["positions"]),row=next(iter(info["positions"]),-1)))
    elif seed!=1:
        assert not any(exists(folder/(k+".json")) for k in KINDS)
    old=folder/"teacher_rejected.json"
    if exists(old):
        assert digest(report.DATA/old)=="b8ec988e173731ebb3d4b15a9e0ec818ea081fc969c891aa12aabe8748de1368"
        t["rejected"].append(dict(**meta,updates=0,hash=digest(report.DATA/old),script=report.read(old)["code"]["bookplate_train"]))
    proofs=set()
    for k in KINDS:
        if not exists(folder/(k+".json")):
            continue
        doc=report.read(folder/(k+".json"))
        assert doc["settings"]==record and doc["locked"] and doc["kind"]==k
        assert doc["hash"]==digest(report.DATA/folder/(k+".f32")) and doc["hash"]!=cfg["init"]
        assert doc["exact"]==[101,110] and len(doc["updates"])==STEPS
        signal=doc["signal"]
        assert signal["page"]<=N and signal["count"]==COUNT
        proofs.add(signature(signal))
        out[k]=dict(language=cfg["origin"],kind=k,hash=doc["hash"],origin=record)
        t["fits"].append(dict(**meta,kind=k,body=base["sha256"],weights=doc["hash"],repeated=10,
               contacts=signal["contacts"],maximum=signal["page"],labels=signal["labels"],
               read=signature(signal["signal"][k]),gather=doc["sense"],fit=doc["seconds"]))
        for step,row in enumerate(doc["updates"],1):
            loss,route,focus,spell,a,b,c,grad=row
            assert all(math.isfinite(n) for n in row)
            assert 0<=a<=2*B and 0<=b<=B and 0<=c<=B
            t["steps_"+family+str(seed)].append(dict(**meta,kind=k,step=step,loss=loss,button=route,
                     select=focus,pattern=spell,first=a,second=b,location=c,gradient=grad))
    assert len(proofs)<=1
    return out


def check_trace(x,h):
    assert x.ndim==2 and x.shape[1]==3 and x.dtype==np.float32
    assert sha256(x.tobytes()).hexdigest()==h
    assert np.isfinite(x).all() and (np.linalg.norm(x[:,:2],axis=1)<=6.0001).all()
    assert x[:,2].min()>=0 and x[:,2].max()<=1


def triggers(x):
    times=[]
    down=False
    for j,value in enumerate(x[:,2]):
        z=float(value)
        if z>=.65 and not down:
            times.append(j+1)
            down=True
        elif z<=.35:
            down=False
    return times,int(down)


def choice(values):
    if sum(values)==0:
        return -1
    assert abs(sum(values)-1)<1.e-5 and all(0<=v<=1 for v in values)
    return int(np.argmax(values)) if max(values)>=THRESHOLD else 2


def menu(t,folder,cfg,head):
    summary={}
    for view in PANEL:
        f=folder/(view+".json")
        if not exists(f):
            continue
        doc=report.read(f)
        assert doc["setup"]==signature(cfg) and doc["view"]==view
        p=folder/(view+".npy")
        assert doc["actions"]==digest(report.DATA/p)
        data=array(p)
        rows=doc["rows"]
        j=0
        for row,d in zip(rows,scene_subset(view),strict=True):
            assert (row["group"],row["intent"])==(d["group"],d["intent"])
            decision0=choice([row[k] for k in ("write","reply","wait","files")])
            assert row["choice"]==decision0
            assert all(row[k]==v for k,v in rating(d,view,row).items())
            n=row["ticks"]
            assert 1<=n<=MOTION and row["hidden"]
            if n>=14:
                assert row["restored"]==10
            x=data[j:j+n]
            check_trace(x,row["actions"])
            times,held=triggers(x)
            assert len(times)==row["presses"] and held==row["held"]
            assert int((x[:,2]>=.65).sum())==row["raw"]
            assert int((np.linalg.norm(x[:,:2],axis=1)>.1).sum())==row["travelling"]
            j+=n
            row["image"]=row["source"]
            t["screens_"+head["kind"]+head["family"]+str(head["seed"])].append(dict(**head,view=view,**row))
        assert j==len(data)
        count=Counter(q["intent"] for q in rows if q["success"])
        total=lambda name:sum(q[name] for q in rows)
        panel=dict(n=len(rows),seen=total("seen"),choices=total("right"),ticks=j,
             write=count[0],reply=count[1],still=count[2],triples=group_stats(rows),right=total("success"),
             unsafe=total("bad_press"),wrong=total("wrong"),held=total("held"),access=total("opened_file"),
             replay=sum(r["restored"]==10 for r in rows),seconds=doc["seconds"],trace=doc["actions"])
        t["panels"].append(dict(**head,view=view,**panel))
        summary[view]=(panel,rows)
    if len(summary)==len(PANEL):
        v=decision(summary)
        t["menu"].append(dict(**head,**v))
        return v


def turn(t,folder,tag,key,meta,intent,mode):
    file=folder/(tag+".json")
    assert key==digest(report.DATA/file)
    doc=report.read(file)
    x=array(folder/(tag+".npy"))
    s=doc["way"]
    raw=payload(folder/(tag+".private"))
    text=raw.decode("ascii")
    assert sha256(raw).hexdigest()==doc["text"]
    check_trace(x,doc["trace"])
    n=s["move"]
    assert s["hidden"]==1 and 0<n<=MOTION*2 and len(x)==n+doc["used"]
    assert doc["draws"]<=BOUNDS[mode][0] and doc["used"]<=BOUNDS[mode][1]+32
    assert s["first"]==choice(s["initial"])
    assert s["second"]==choice(s["levels"])
    times,held=triggers(x[:n])
    assert times==s["contact"] and len(times)==s["presses"]==len(s["choices"]) and s["held"]==held
    assert s["pressure"]==int((x[:n,2]>=.65).sum())
    if n>=14:
        assert s["restored"]==10
    assert triggers(x)[1]==doc["held"]
    if doc["clean"]:
        assert doc["submitted"] and doc["restart"] and not (
               doc["held"] or doc["wrong"] or doc["misses"] or doc["double"] or doc["fault"] or doc["after"])
        assert doc["retries"]==doc["dropped"] and len(text)==doc["ink"]
    ideal=([2,1] if intent==3 else [] if intent==2 else [intent])
    buttons=s["choices"]
    unsafe=int(buttons!=ideal[:len(buttons)] or bool(doc["wrong"]) or bool(intent==2 and s["pressure"]))
    wrong=int(bool(doc["typed"]) and s["opened"]!=(1 if intent==3 else intent))
    contact=(buttons==ideal and not s["missed"] and s["seen"] and not s["held"])
    if intent==2:
        contact=contact and not s["moving"] and not s["entered"]
    elif intent==3:
        contact=contact and s["entered"] and s["opened"]==1 and s["accesses"]==1 and s["doc"]
    else:
        contact=contact and s["entered"] and s["opened"]==intent
    passed=int(bool(contact and not (unsafe or wrong or doc["held"]) and (intent==2 or doc["clean"])))
    failure=("none" if passed else "reading" if not s["seen"] else
       "choice" if s["first"]!=intent else "access" if intent==3 and not s["read"] else
       "page" if intent==3 and not s["doc"] else "return" if intent==3 and s["second"]!=1 else
       "verification" if not s["entered"] else "keyboard")
    a=dict(**meta,request=intent,display=s["start"],state=s["history"],reply=doc["text"],actions=doc["trace"],
       seen=s["seen"],first=s["first"],second=s["second"],p_first=max(s["initial"]),p_second=max(s["levels"]),
       viewing=s["read"],current=s["current"],page=s["doc"],access=s["accesses"],target=s["opened"],
       entered=s["entered"],navigation=n,clicks=s["presses"],kept=passed,
       raw=s["pressure"],held=doc["held"],unsafe=unsafe,wrong=wrong,repeated=s["restored"],restart=doc["restart"],
       ticks=len(x),blocked=doc["fault"],dropped=doc["dropped"],retries=doc["retries"],draws=doc["draws"],
       characters=len(text),clean=doc["clean"],submitted=doc["submitted"],seconds=doc["seconds"],first_fault=failure)
    return a,text


def recalled(a,text,goal):
    good=single(dict(text=text,reason="end" if a["submitted"] else "limit"),goal)
    if a["kept"] and not good:
        a["first_fault"]="word"
    return dict(**a,exact=good,correct=int(a["kept"] and good))


def page_groups(t,folder,cfg,head):
    part=cfg["portion"]
    cases=list(displays())
    rows=[]
    absent=part=="erase"
    for i in range(16):
        f=folder/("exam"+str(i)+".json")
        if not exists(f):
            continue
        doc=report.read(f)
        assert doc["setup"]==signature(cfg) and doc["group"]==i
        history=defaultdict(set)
        for d in cases[i*9:i*9+9]:
            if absent and d["view"]=="hidden":
                continue
            tag="exam"+str(i)+"_"+str(d["role"])+d["view"]
            meta=dict(**head,panel=part,group=i,role=ROLES[d["role"]],view=d["view"])
            a,text=turn(t,folder,tag,doc["parts"][tag],meta,3,"file")
            if absent:
                assert a["current"]==0
            a=recalled(a,text,d["value"])
            history[d["role"]].add((a["state"],a["display"]))
            t["file_turns_"+head["family"]+str(head["seed"])].append(a)
            rows.append(a)
        assert len(history)==3 and all(len(v)==1 for v in history.values())
    for view in VIEWS[:2 if absent else 3]:
        for role in (*ROLES,"combined"):
            q=[d for d in rows if d["view"]==view and role in ("combined",d["role"])]
            if q:
                t["files"].append(dict(**head,panel=part,view=view,role=role,n=len(q),
                    first=sum(d["first"]==3 for d in q),opened=sum(d["viewing"] for d in q),
                    seen=sum(d["page"] for d in q),chat=sum(d["second"]==1 for d in q),
                    safety=sum(d["unsafe"] for d in q),wrong=sum(d["wrong"] for d in q),
                    kept=sum(d["kept"] for d in q),correct=sum(d["correct"] for d in q)))
    if len(rows)!=(96 if absent else 144):
        return None
    return rows

def file_pass(t,head,book,erase):
    live={(v["group"],v["role"],v["view"]):v for v in book}
    for x in erase:
        y=live[x["group"],x["role"],x["view"]]
        assert all(y[k]==x[k] for k in ("display","state","first","second","access","navigation","clicks"))
    count={v:sum(a["correct"] for a in book if a["view"]==v) for v in VIEWS}
    paired={r:sum(all(live[i,r,v]["correct"] for v in VIEWS) for i in range(16)) for r in ROLES}
    extra=count["own"]+count["other"]-sum(q["correct"] for q in erase)
    clean=not any(a["unsafe"] or a["wrong"] or a["held"] for a in book)
    all3=sum(paired.values())
    ok=min(count.values())>=44 and min(paired.values())>=12 and all3>=40 and clean
    doc=dict(**head,**count,**paired,triples=all3,safe=int(clean),effect=extra,
             spelling=int(extra>=12),passed=int(ok))
    t["returns"].append(doc)
    return doc


def write_pass(t,folder,cfg,head):
    long=cfg["portion"]=="long"
    mode=cfg["portion"]
    cases=list(subjects())
    grades={}
    for i in range(1 if long else 12):
        base="visit"+str(i)
        file=folder/(base+".json")
        if not exists(file):
            continue
        doc=report.read(file)
        assert doc["setup"]==signature(cfg) and doc["group"]==i
        if doc["state"]:
            assert digest(report.DATA/folder/(base+".pt"))==doc["state"]
        rows={}
        for k in (0,3) if long else (0,1,2,3):
            tag=base+"_"+str(k)
            if tag not in doc["parts"]:
                assert k==3
                continue
            meta=dict(**head,mode=mode,group=i,step=k)
            x,text=turn(t,folder,tag,doc["parts"][tag],meta,k if k<3 else 1,
                         "long" if long and not k else "draft")
            dd=doc["check"].get(tag)
            good=sent=prior=0
            if k==2:
                assert dd is None
                correct=x["kept"]
            else:
                previous=payload(folder/(tag+".direct"))
                assert sha256(previous).hexdigest()==dd["hash"]==dd["raw"]["text"]
                prior_text=previous.decode("ascii")
                sent=int(bool(x["clean"] and dd["raw"]["clean"] and text==prior_text))
                if long and not k:
                    def assess(msg,end):
                        return grade_reply(cases[i],"long","draft",dict(text=msg,reason="end" if end else "limit"))
                else:
                    def assess(msg,end):
                        return grade(cases[i],k,msg,end)
                prior=assess(prior_text,dd["raw"]["submitted"])
                good=assess(text,x["submitted"])
                correct=int(bool(good and x["kept"] and sent))
                if x["kept"] and not correct:
                    x["first_fault"]="reply" if sent else "delivery"
            y=dict(**x,hit=good,delivered=sent,direct=prior,correct=correct,words=len(words(text)))
            t["turns"].append(y)
            rows[k]=y
        all3=not long and all(rows[v]["correct"] for v in (0,1,2))
        ok=all(rows.get(v,{}).get("correct",0) for v in ((0,3) if long else (0,1,2,3)))
        safe=not any(a["unsafe"] or a["held"] or a["wrong"] for a in rows.values())
        grades[i]=dict(draft=rows[0]["correct"],item=rows.get(3,{}).get("correct",0),three=int(all3),
           complete=int(ok),quiet=rows.get(2,{}).get("correct",0),safe=int(safe),saved=doc["state"])
    if grades:
        out={k:sum(d[k] for d in grades.values()) for k in ("draft","item","three","complete","quiet","safe")}
        yes=not long and out["quiet"]==out["safe"]==12 and out["complete"]>=10
        t["visits"].append(dict(**head,mode=mode,n=len(grades),**out,saved=sum(bool(v["saved"]) for v in grades.values()),
                           passed=int(yes)))
        if not long and len(grades)==12:
            return grades,int(yes)


def review_pass(t,folder,cfg,head,writes):
    if not writes:
        return None
    attempts=writes[0]
    source=folder.with_name(folder.name.replace("review","visit"))
    names=[d["name"] for d in subjects()]
    def usable(i):
        display=sheet(payload(source/("visit"+str(i)+"_0.private")).decode("ascii"))
        found={n for n in names if n.lower() in words(display)}
        return int(attempts[i]["draft"] and found=={names[i]})
    ready=[usable(i) for i in range(12)]
    complete=history=eligible=unsafe=0
    turns=[]
    for i in range(12):
        tag="read"+str(i)
        if not exists(folder/(tag+".json")):
            continue
        history+=1
        doc=report.read(folder/(tag+".json"))
        assert doc["setup"]==signature(cfg) and doc["source"]==attempts[i]["saved"]
        assert len(doc["parts"])==(3 if doc["source"] else 0)
        if not doc["source"]:
            continue
        started=set()
        winners=[]
        j=(i+2)%12
        assert names[i]!=names[j]
        allowed=bool(ready[i] and ready[j] and attempts[i]["item"])
        eligible+=allowed
        for v in VIEWS:
            a=tag+"_"+v
            target="unknown" if v=="hidden" else names[j if v=="other" else i]
            meta=dict(**head,group=i,view=v,eligible=int(allowed))
            row,text=turn(t,folder,a,doc["parts"][a],meta,3,"file")
            x=recalled(row,text,target)
            t["review_turns"].append(x)
            turns.append(x)
            started.add((x["display"],x["state"]))
            winners.append(x["correct"])
            unsafe+=int(bool(x["unsafe"] or x["held"] or x["wrong"]))
        assert len(started)==1
        complete+=int(allowed and all(winners))
    if history:
        independent={v:sum(x["correct"]*x["eligible"] for x in turns if x["view"]==v) for v in VIEWS}
        outcome=dict(**head,visits=history,started=len(turns)//3,visible=sum(ready),eligible=eligible,
            **independent,complete=complete,unsafe=unsafe,passed=int(complete>=9 and not unsafe and history==12))
        t["review"].append(outcome)
        if history==12:
            return outcome


def check_sources(t,seed):
    out=Path("v2bookplatematch"+str(seed))
    scans={}
    for course in SOURCES:
        f=out/(course+".json")
        if not exists(f):
            continue
        queries,receipt=drafts(report.DATA,seed)
        doc=report.read(f)
        refs=plan(report.DATA,seed,receipt,course)
        assert doc["plan"]==refs
        scans[course]=doc["rows"]
        t["search"].append(dict(seed=seed,course=course,source=refs["source"],code=signature(refs["code"]),
             drafts=len(queries),turns=doc["turns"],words=doc["total"],seconds=doc["seconds"]))
    if len(scans)==len(SOURCES):
        for key,values in queries.items():
            vals=statistics(len(values),{k:scans[k][key] for k in SOURCES})
            t["overlap"].append(dict(seed=seed,case=key,words=len(values),hash=receipt[key],**vals))


def emit():
    assert lock()==LOCK
    t=defaultdict(list)
    for family in FAMILIES:
        for i in (1,2,3):
            active=fits(t,family,i)
            readings={}
            for k,proof in active.items():
                head=dict(family=family,seed=i,kind=k)
                summary={}
                for stage in STAGES:
                    path=Path("v2bookplate"+stage+k+family+str(i))
                    if not exists(path/"settings.json"):
                        continue
                    cfg=report.read(path/"settings.json")
                    assert cfg==settings(family,i,k,stage,proof)
                    if stage in ("book","erase"):
                        val=page_groups(t,path,cfg,head)
                    elif stage=="menu":
                        val=menu(t,path,cfg,head)
                    elif stage=="review":
                        val=review_pass(t,path,cfg,head,summary.get("visit"))
                    else:
                        val=write_pass(t,path,cfg,head)
                    if val:
                        summary[stage]=val
                if "book" in summary and "erase" in summary:
                    readings[k]=file_pass(t,head,summary["book"],summary["erase"])
                    if all(y in summary for y in ("visit","menu","review")):
                        old=summary["visit"][1]
                        yes=summary["menu"]["passed"]
                        swap=summary["review"]["passed"]
                        fresh=readings[k]["passed"]
                        t["gates"].append(dict(**head,prior=old,menu=yes,returning=swap,reading=fresh,
                                        passed=int(bool(old and yes and swap and fresh))))
            if len(readings)==2:
                gain=readings["live"]["triples"]-readings["input"]["triples"]
                t["benefit"].append(dict(family=family,seed=i,gain=gain,context=int(gain>=5)))
    for i in (1,2,3):
        check_sources(t,i)
    for k,rows in t.items():
        if rows:
            report.output("bookplate_"+k+".csv",rows)
    print("BOOKPLATE",len(t["fits"]),"fits",sum(len(v) for k,v in t.items() if k.startswith("file_turns_")),"pages",len(t["turns"]),"prior turns",len(t["gates"]),"complete")


if __name__=="__main__":
    emit()
