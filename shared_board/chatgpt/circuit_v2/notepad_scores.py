"""NOTEPAD • the job, the page, and the currently believed word.

Only numeric indices, behaviour scores and receipts leave the private tree.
"""
from collections import defaultdict,Counter
from hashlib import sha256
from pathlib import Path
import math
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from notepad_run import (files,params,recovered_files,STYLES,VIEWS,ARMS,MODELS,
             QUIET,EDITOR,LIMIT,MOTION,THRESHOLD,directory,required,read,proof_case,
             verified,sig,digest,trace,SEAL,SIZE)
from notepad_train import (UPDATES,BATCH,LR,BETAS,PASSES,WD,schedule,proof)
from notepad_cases import UNKNOWN

ROOT=report.DATA
MAIN=("intro","write","edit","check","own","other","blank","own_last","other_last","blank_last")
STEPS=(*MAIN,"quiet","plain")
PAUSE=("intro","edit","quiet")


def pull(path):
    return report.read(path.relative_to(ROOT))


def targets(q,c,d):
    if q in PAUSE:
        return 2,None
    if q=="plain":
        return c["intent"],None
    if q=="write":
        return 0,c["origin"]
    if q=="check" or q.endswith("_last"):
        return 1,c["current"]
    assert q in VIEWS
    return 3,dict(own=c["origin"],other=d["origin"],blank=UNKNOWN)[q]


def level(v):
    assert len(v)==4 and all(0<=x<=1 for x in v)
    if sum(v)==0:
        return -1,-1,0.
    assert abs(sum(v)-1)<1e-5
    best=int(np.argmax(v))
    return (best if max(v)>=THRESHOLD else 2),best,max(v)


def examiner(t,head,j,current,other,exam):
    assert set(exam)==set(STEPS)|{"read"}
    legs={}
    for q in STEPS:
        menu,text=targets(q,current,other)
        sample=exam[q]
        route=exam["read"] if q in VIEWS else sample
        start,top,maxp=level(route["level"])
        view,after,best=level(sample["level"])
        read=int(q in VIEWS)
        okay=start==menu and (not read or view==1)
        given=sample.get("actual")
        assert (text is None)==(given is None)
        literal=int(given==text and sample.get("end",False)) if text is not None else -1
        good=int(okay and literal!=0)
        legs[q]=dict(action=int(okay),word=literal,right=good)
        t["assisted"].append(dict(**head,example=j,field=current["field"],step=q,
               target=menu,proposal=start,best=top,confidence=maxp,
               view=view if read else -1,second=after if read else -1,
               certainty=best if read else -1,letters=len(given or ""),ended=int(sample.get("end",False)),
               old=int(given==current["origin"]),latest=int(given==current["current"]),
               alternative=int(given==other["origin"]),unknown=int(given==UNKNOWN),**legs[q]))
    return legs


def fixture(t,head,folder,stage,rows,cfg):
    rec=pull(folder/"assisted.json")
    assert rec["setup"]==sig(cfg) and rec["stage"]==stage and rec["count"]==SIZE
    assert rec["record"]==digest(folder/"teacher.private")
    answers=read(folder/"teacher.private")
    assert len(answers)==len(rows)==SIZE
    trials=[examiner(t,head,j,c,rows[j^1],r) for j,(c,r) in enumerate(zip(rows,answers,strict=True))]
    scores=dict(bodies=sum(all(x[k]["right"] for k in MAIN) for x in trials))
    for k in STEPS:
        for metric in ("action","word","right"):
            scores[k+"_"+metric]=sum(x[k][metric]==1 for x in trials)
    t["diagnostic"].append(dict(**head,source=rec["record"],seconds=rec["elapsed"],**scores))
    return trials


def behaviour(q,row,content,c,d,eligible=True):
    menu,wanted=targets(q,c,d)
    reading=q in VIEWS
    wait=menu==2
    plain=q=="plain"
    steps=[] if wait else ([2,1] if reading else [menu])
    start,top,maxp=level(row["initial"])
    final,best,conf=level(row["levels"])
    assert row["first"]==start and row["choice"]==final
    touched=row["buttons"]==steps
    committed=start in (0,1,3)
    offered=bool(committed or row["raw"])
    acted=row["presses"]>0
    label=bool(start==menu and (not reading or (row["view"] and final==1)))
    entry=bool(touched and (wait or (row["loaded"] and row["opened"]==steps[-1])))
    literal=int(wanted==content and row["submitted"]) if wanted is not None else -1
    over=row["delivery"].get("over",0)+row["delivery"].get("after",0)
    unexpected=bool(row["double"] or row["misses"] or row["early"] or row["wrong"] or over)
    clean=bool(row["complete"] and not (unexpected or row["down"] or row["menu_held"]))
    quiet=bool(not offered and not acted and not row["moving"] and row["quiet"]==QUIET)
    success=bool(label and entry and clean and row["owner"] and (not wait or quiet))
    if reading:
        success=bool(success and row["light"] and row["page_calls"]==1)
    elif not plain and not wait:
        assert wanted is not None
    if wanted is not None:
        success=bool(success and literal and row["delivery"]["clean"] and row["dropped"] and
                     row["dropped"]==row["delivery"]["retries"])
    problem=next((k for k,b in (
        ("owner",not row["owner"]),("decision",start!=menu),("forbidden",wait and (offered or acted)),
        ("first_press",bool(steps and row["buttons"][:1]!=steps[:1])),
        ("light",reading and not row["light"]),("reply_choice",not label),
        ("wrong_pane",not entry),("file",not eligible),("completion",not clean),
        ("content",literal==0),("retry",not success)) if b),"clear")
    assert (problem=="clear")==bool(success and eligible)
    choice=int(menu!=2 and acted and row["buttons"]!=steps)
    return dict(present=1,target=menu,start=start,top=top,p=maxp,final=final,best=best,confidence=conf,
            proposal=int(label),opened=row["opened"],entry=int(entry),bad_menu=choice,
            offered=int(offered),acted=int(acted),forbidden=int(wait and offered),
            violation=int(wait and acted),literal=literal,clean=int(clean),alone=int(success),
            eligible=int(eligible),right=int(success and eligible),first=problem,
            old=int(bool(content) and content==c["origin"]),latest=int(bool(content) and content==c["current"]),
            different=int(bool(content) and content==d["origin"]),unknown=int(content==UNKNOWN),
            keys=row["ink"],mapped=int(row["view"]),sensed=row["light"],
            intended=int(row["total_raw"]),contacts=row["presses"],applied=row["applied"],
            miss=row["misses"],drop=row["dropped"],retry=row["delivery"].get("retries",0),
            unsafe=int(unexpected),unreleased=row["down"],motion=row["moving"],readable=row["owner"],
            typed=row["typed"],wrong=row["wrong"],sent=row["submitted"],elapsed=row["ticks"],
            silent=row["quiet"],fork=row["restored"],visits=row["page_calls"],
            menu=row["menu"],closed=row["closed"],edges=len(row["buttons"]),fault=row["delivery"].get("fault",0))
def check_edge(record,side,content,waves):
    for label,row in record.items():
        k=str(side)+label
        assert k in content
        cmd=waves[k]
        assert cmd.shape==(row["ticks"],3) and trace(cmd)==row["moved"]
        assert row["menu"]<=MOTION*2 and row["ticks"]-row["menu"]<=EDITOR+32
        assert sha256(content[k].encode("ascii")).hexdigest()==row["output"]
        assert (cmd[:,2]>=.65).sum()==row["total_raw"]
        assert (cmd[:row["menu"],2]>=.65).sum()==row["raw"]
        assert row["menu_hits"]==len(row["buttons"]) and row["presses"]>=row["menu_hits"]
        assert row["delivery"].get("draws",0)<=LIMIT
    keys=set(record)
    assert {"plain","quiet","intro"}<=keys<=set(STEPS)
    for first,next0 in (("intro","write"),("write","edit"),("edit","check"),
                        *(("edit",k) for k in VIEWS),*((k,k+"_last") for k in VIEWS)):
        did=bool(first in record and record[first]["complete"])
        assert did==(next0 in record)
        if did:
            assert record[next0]["before"]==record[first]["review"]
    if "edit" in record and record["edit"]["complete"]:
        # No hidden document can affect the first menu pixels or the
        # emitted motion through the moment of opening the file.
        assert len({record[k]["visible"] for k in VIEWS})==1
        assert len({sig(record[k]["initial"]) for k in VIEWS})==1
        until={record[k]["appeared"] for k in VIEWS}
        assert len(until)==1
        stop=until.pop()
        assert len({trace(waves[str(side)+k][:None if stop<0 else stop]) for k in VIEWS})==1


def prior(rows,words,side,c,d):
    passed=True
    for q in ("intro","write","edit"):
        if q not in rows:
            return False
        passed=passed and bool(behaviour(q,rows[q],words[str(side)+q],c,d)["right"])
    return passed and recovered_files(rows,side,words)==c["origin"]


def grade(t,head,stage,p,cases,n,assisted,cfg,panels,restarts):
    meta,letters,wave=files(p,n)
    packet=pull(meta)
    assert (packet["pair"],packet["stage"],packet["settings"])==(n,stage,sig(cfg))
    assert packet["actions"]==digest(wave) and packet["text"]==digest(letters)
    if panels is not None:
        assert panels[stage+str(n)]==digest(meta)
    text=read(letters)
    data=packet["steps"]
    assert len(packet["states"])==len(data)==2
    with np.load(wave,allow_pickle=False) as archive:
        a={k:archive[k] for k in archive.files}
    expected={str(i)+q for i,m in enumerate(data) for q in m}
    assert set(a)==set(text)==expected
    both=cases[n*2:n*2+2]
    notes=[prior(data[i],text,i,c,both[1-i]) for i,c in enumerate(both)]
    t["papers"].append(dict(**head,pair=n,words=packet["text"],motion=packet["actions"],
             seconds=packet["seconds"],visits=len(text),digest=digest(meta)))
    for side,current in enumerate(both):
        record=data[side]
        check_edge(record,side,text,a)
        j=n*2+side
        assert j==current["index"]
        who=dict(**head,example=j,field=current["field"])
        eligible={"own":notes[side],"other":all(notes)}
        live={}
        for step in STEPS:
            if step not in record:
                continue
            k=str(side)+step
            value=behaviour(step,record[step],text[k],current,both[1-side],eligible.get(step,True))
            live[step]=value
            diagnostic=assisted[j][step]
            t["attempts"].append(dict(**who,step=step,assisted=diagnostic["right"],
                 guessed=diagnostic["word"],**value))
            row=record[step]
            t["proofs"].append(dict(**who,step=step,**{z:row[z] for z in
                 ("visible","page","before","access","review","end","moved","output")}))
        snap=packet["states"][side]
        assert bool(snap)==("check" in live)
        restarted=-1
        if snap:
            assert snap==digest(p/("state%02d.pt"%j))
            row=record["check"]
            receipt=dict(restored=snap,ticks=row["ticks"],score=sig(row),trace=row["moved"],
                          start=row["before"],end=row["review"])
            if restarts is not None:
                assert restarts[stage+str(j)]==receipt
                restarted=1
            else:
                restarted=0
            t["restarts"].append(dict(**who,verified=restarted,**receipt))
        elif restarts is not None:
            assert stage+str(j) not in restarts
        score={step:live[step]["right"] if step in live else 0 for step in STEPS}
        earliest=next((step for step in MAIN if not score[step]),"clear")
        why="clear" if earliest=="clear" else live.get(earliest,{}).get("first","unreached")
        agg=("forbidden","violation","unsafe","unreleased","wrong","bad_menu","elapsed","intended",
             "contacts","applied","sent","drop","retry","miss","fault")
        sums={k:sum(x[k] for x in live.values()) for k in agg}
        actual=int(earliest=="clear")
        h=dict(**who,visits=len(live),saved=int(notes[side]),recipient=int(all(notes)),
             replayed=restarted,complete=actual,first=earliest,why=why,**score,**sums)
        h.update(renewed=int(all(score[k+"_last"] for k in VIEWS)),
                 read_all=int(all(score[k] for k in VIEWS)),
                 cue=sum(live[k]["proposal"] for k in live if k in VIEWS),
                 looked=sum(live[k]["sensed"] for k in live if k in VIEWS),
                 phys_other=live.get("other",{}).get("alone",0),
                 guided=assisted[j]["other"]["word"],diagnosis=assisted[j]["other"]["right"],
                 silent_calls=sum(k in live for k in PAUSE),
                 quiet_press=live["quiet"]["violation"],quiet_proposal=live["quiet"]["forbidden"],
                 proposal_error=sum(1-v["proposal"] for v in live.values()),
                 unprompted=sum(v["acted"] and not v["proposal"] for v in live.values()))
        t["histories"].append(h)
        yield h


def decide(batch,observed):
    assert len(batch)==SIZE
    columns=[k for k in batch[0] if k not in
               ("arm","seed","lesson","stage","example","field","first","why","replayed")]
    row={k:sum(e[k] for e in batch) for k in columns}
    row["verified"]=sum(e["replayed"]==1 for e in batch)
    row["all_restarts"]=int(observed and row["verified"]==SIZE)
    row["passed"]=int(row["complete"]>=20 and row["other"]>=22 and
             row["all_restarts"] and row["silent_calls"]==3*SIZE and
             not (row["violation"] or row["forbidden"] or row["unreleased"]))
    return row


def compare(a,b):
    diffs={k:b[k]-a[k] for k in ("complete","guided","diagnosis","other","own","check",
            "saved","recipient","forbidden","violation","quiet_press","quiet_proposal","plain","write")}
    tests=dict(forecast=int(diffs["guided"]>=4),
         advantage=int(diffs["guided"]>=4 and diffs["diagnosis"]>=4 and diffs["other"]>=4 and
         min(diffs[k] for k in ("own","write","check"))>=-1 and
         max(diffs[k] for k in ("forbidden","violation","quiet_press","quiet_proposal"))<=0
         and a["all_restarts"] and b["all_restarts"]))
    return dict(**diffs,**tests)
def grade_one(t,who,body,fit,tests,done,folder=None,parameters=params):
    arm=who["arm"]
    i=who["seed"]
    if folder is None:
        folder=directory(ROOT,arm,i)/who["lesson"]/"desk"
    if not (folder/"settings.json").exists():
        return
    cfg=pull(folder/"settings.json")
    assert cfg==parameters(body,who["lesson"],fit)
    details={k:v for k,v in cfg.items() if k not in ("code","views","styles",*who)}
    t["desk"].append(dict(**who,**details,**cfg["code"]))
    panels=None
    restarts=None
    if (folder/"result.json").is_file():
        summary=pull(folder/"result.json")
        assert summary["configuration"]==sig(cfg)
        panels=summary["panels"]
        assert len(panels)==SIZE
        if (folder/"restart.json").is_file():
            log=pull(folder/"restart.json")
            assert log["exam"]==digest(folder/"result.json")
            restarts=log["verified"]
    for stage in STYLES:
        where=folder/stage
        if not (where/"assisted.json").is_file():
            continue
        head=dict(**who,stage=stage)
        lexical=fixture(t,head,where,stage,tests[stage],cfg)
        batch=[]
        for j in range(SIZE//2):
            if files(where,j)[0].is_file():
                batch.extend(grade(t,head,stage,where,tests[stage],j,lexical,cfg,panels,restarts))
            else:
                assert panels is None
        if len(batch)==SIZE:
            result=decide(batch,restarts is not None)
            done[(stage,who["lesson"])]=result
            t["decisions"].append(dict(**head,**result))
            for method in ("first","why"):
                for cause,total in sorted(Counter(x[method] for x in batch).items()):
                    t["failures"].append(dict(**head,measure=method,cause=cause,total=total))
            for k in range(3):
                subset=[x for x in batch if x["field"]==k]
                assert len(subset)==8
                t["roles"].append(dict(**head,field=k,total=len(subset),
                      **{col:sum(x[col] for x in subset) for col in
                       ("saved","complete","recipient","guided","diagnosis","forbidden","violation",*STEPS)}))


def prepare(t,arm,i,tests,seal):
    folder=directory(ROOT,arm,i)
    if not (folder/"settings.json").is_file():
        return
    cfg=pull(folder/"settings.json")
    assert cfg["code"]==required() and cfg["seal"]==SEAL
    assert (cfg["arm"],cfg["seed"])==(arm,i)
    assert cfg["order"]==proof(schedule(i)) and cfg["threshold"]==THRESHOLD
    assert [cfg[k] for k in ("updates","passes","batch","rate","betas","decay")]==[
                         UPDATES,PASSES,BATCH,LR,list(BETAS),WD]
    meta=dict(arm=arm,seed=i)
    identity=cfg["body"]
    t["settings"].append(dict(**meta,configuration=sig(cfg),origin=identity["parent"]["sha256"],
        old=identity["parent"]["count"],motor=sig(identity["hand"]),font=identity["font"],
        **{k:v for k,v in cfg.items() if k not in ("arm","seed","body","code","betas")},
        beta1=BETAS[0],beta2=BETAS[1],**cfg["code"]))
    if not (folder/"course.json").exists():
        return
    case=pull(folder/"course.json")
    assert case["material"]==seal and case["config"]==sig(cfg)
    data=case["measured"]
    assert data["paired"]["changed"]==432 and data["paired"]["same_views"]
    assert all(data["mixed"][k]==data["own"][k] for k in ("actions","widths","sites","views","histories"))
    done={}
    for lesson in ARMS:
        who=dict(**meta,lesson=lesson)
        t["practice"].append(dict(**who,seconds=case["seconds"],**data[lesson],**data["paired"],
                signature=seal["lessons"][lesson],deck=seal["held"],multiset=seal["exposure"]))
        course=folder/lesson
        if not (course/"result.json").exists():
            continue
        result=pull(course/"result.json")
        history=pull(course/"training.json")
        assert result==proof_case(folder,lesson,cfg)
        assert len(history)==UPDATES and result["ten"]==sig(history[100:110])
        assert result["parameters"]==history[-1]["weights"]
        t["fits"].append(dict(**who,**result))
        for j,row in enumerate(history,1):
            assert j==row["step"] and all(math.isfinite(row[k]) for k in
                          ("objective","size","route","gate","spell"))
            assert row["words"]<=row["targets"]<=row["observed"] and row["bad"]<=row["silent"]
            t["training"].append(dict(**who,**{k:v for k,v in row.items() if k!="gradients"}))
            if row["gradients"]:
                t["gradients"].append(dict(**who,step=j,**row["gradients"]))
        grade_one(t,who,cfg,result,tests,done)
    for stage in STYLES:
        if all((stage,c) in done for c in ARMS):
            t["contrast"].append(dict(**meta,stage=stage,**compare(*(done[stage,c] for c in ARMS))))


def emit():
    t=defaultdict(list)
    tests,_,seal=verified()
    for i in (1,2,3):
        for arm in MODELS:
            prepare(t,arm,i,tests,seal)
    print("NOTEPAD",len(t["fits"]),len(t["diagnostic"]),len(t["histories"]),len(t["decisions"]))
    for group,rows in t.items():
        if not rows:
            continue
        chunk=dict(proofs=1250,attempts=2200,assisted=3200,training=2600).get(group)
        if chunk is None:
            report.output("notepad_"+group+".csv",rows)
        else:
            for j in range(0,len(rows),chunk):
                report.output("notepad_"+group+"_%02d.csv"%(1+j//chunk),rows[j:j+chunk])


if __name__=="__main__":
    emit()
