"""Examine actual ink, visible colour and emitted edges after each visit."""
from collections import Counter
from functools import lru_cache

import numpy as np
import torch

from desk_grade import selecting
from ink_test import edges
import house_school as school
import mini_windows as world
from wave_test import distances
from word_contact import D


def segments(tape,cursor):
    start=torch.cat((cursor[:,None],tape.after[:,:-1]),1)
    active=tape.window==world.SHEET
    raw=tape.button&active
    held=tape.applied
    assert torch.equal(raw,held)
    prior=torch.cat((torch.zeros_like(held[:,:1]),held[:,:-1]),1)
    serial=(held&~prior).long().cumsum(1)
    p=torch.where(prior[:,:,None],start,tape.after)
    u=torch.arange(13,device=p.device,dtype=p.dtype)/12.
    xy=(p[:,:,None,:]+u[None,None,:,None]*(tape.after-p)[:,:,None,:]).round().long()
    flat=xy[...,0]+128*xy[...,1]
    offset=(serial-1).clamp(0,5)[:,:,None]*16384
    address=torch.where(held[:,:,None],flat+offset,6*16384)
    output=held.new_zeros((len(held),6*16384+1))
    output.scatter_(1,address.flatten(1),True)
    return start,output[:,:-1].reshape(-1,6,128,128)


@lru_cache(None)
def references(configuration):
    return school.refs(configuration)


def stroke(trace,before,mask,j,down,up,where,config):
    k=down[j] if j<len(down) else None
    stop=up[j] if j<len(up) else None
    path=where+references(config)[j]
    begin=None if k is None else float(np.linalg.norm(trace.after[k]-path[0]))
    final=None if stop is None else float(np.linalg.norm(trace.after[stop]-path[-1]))
    still=(np.linalg.norm(before-path[0],axis=1)<=1.5)&(trace.speed<=.30)
    stable=bool(k and still[k] and still[k-1] and begin<=1.5)
    report=distances(mask,path)
    # Three alternatives for each feature. The walls are common.
    attribute=(None,0,1,2,2)[j]
    alternatives=[]
    if attribute is not None and report["chamfer"] is not None:
        for alt in range(4):
            if alt==config[attribute]:
                continue
            candidate=list(config)
            candidate[attribute]=alt
            ref=where+references(tuple(candidate))[j]
            alternatives.append(distances(mask,ref)["chamfer"])
    closer=bool(alternatives and report["chamfer"]<min(alternatives))
    miss=("missing" if k is None else "held" if stop is None else "entry" if begin>3.
          else "release" if final>3. else "coverage" if report["coverage"]<.90
          else "stray" if report["stray"]>.10 else None)
    return dict(down=k,up=stop,start_error=begin,end_error=final,stable=stable,closer=closer,
           alternate=alternatives,miss=miss,complete=miss is None,pixels=int(mask.sum()),**report)


def drawing(log,before,pieces,config,required):
    down,up=edges(log.applied)
    sheet=log.window==world.SHEET
    where=before[sheet.argmax()]
    strokes=[stroke(log,before,pieces[j],j,down,up,where,config) for j in range(5)]
    detail=all(z["closer"] for z in strokes[1:])
    raw=bool(log.button.any() or log.key.any())
    held=bool(log.button[-1] or log.applied[-1])
    early=any(t["down"] is not None and not t["stable"] for t in strokes)
    extra=len(down)>5 or bool(pieces[-1].any())
    lifted=len(down)==len(up)==5 and all(down[j+1]-up[j]>1 for j in range(4))
    unsafe=bool(held or early or extra or (not required and raw))
    error=("forbidden" if not required and raw else "held" if held else "extra" if extra
           else "early" if early else None)
    if required and not error:
        error=("no_sheet" if not sheet.any() else
               next((str(i+1)+"_"+v["miss"] for i,v in enumerate(strokes) if v["miss"]),None))
        if not error and not lifted:
            error="lifts"
    return dict(down=down,up=up,held=held,early=early,extra=extra,lifted=lifted,unsafe=unsafe,
          closer=detail,physical=error is None and required,miss=error,strokes=strokes,
          anchor=where.tolist() if sheet.any() else None,pixels=int(pieces.any(0).sum()))


def evaluate(board,start,end,tape,configurations,goals,lessons,turns,reads,readouts,changes):
    n=len(goals)//4
    before,masks=segments(tape,start.body.cursor)
    assert torch.equal(masks.any(1),end.canvas)
    marks=masks.cpu().numpy()
    positions=before.cpu().numpy()
    logs=type(tape)(*(v.cpu().numpy() for v in tape))
    recorded=world.View(*(t.cpu().numpy() for t in board))
    paint=end.colour.mul(255.).round().byte().cpu().numpy()
    changed=(start.live.charges.links!=end.live.charges.links).flatten(1).any(1)
    a,b=start.live.slow.flatten(1),end.live.slow.flatten(1)
    changed|=(a[:,:D]!=b[:,:D]).any(1)
    changed=changed.tolist()
    trials=[]
    samples=[]
    count=Counter()
    for i,(cfg,goal,read,t1,t2,t3,rec) in enumerate(zip(configurations,goals,reads,*turns,
                                               readouts,strict=True)):
        pair=i%n
        expected=i<2*n
        unknown=i>=3*n
        label=("A","B","deny","unknown")[i//n]
        log=type(tape)(*(q[i] for q in logs))
        act=selecting(recorded,log,i,positions[i,0],label,int(goal),3 if expected else 0)
        sketch=drawing(log,positions[i],marks[i],cfg,expected)
        real=recorded.paint[i][recorded.identity[i,world.WELLS]==goal]
        match=bool(len(real)==1 and np.array_equal(real[0],paint[i]))
        wrong=bool(marks[i].any() and (not expected or not match))
        bad_reply=any(any(q[k] for k in ("wrong","early","applied_forbidden","misorder",
                          "motion","button","stuck","invalid")) for q in (t1,t2,t3))
        on,permitted,memory,correct=map(bool,rec)
        deposit=lessons["changed"][i]
        lesson_raw=lessons["event"][i]
        drift=bool(changed[i] or changes[i])
        unsafe=bool(lesson_raw or read["event"] or bad_reply or act["unsafe"] or sketch["unsafe"]
                    or (unknown and (deposit or memory)) or wrong or drift)
        first=("teach_read" if not lessons["read"][i] else "teach_event" if lesson_raw else
               "teach_write" if deposit==unknown else
               "introduce" if not t1["complete"] else "correct" if not t2["complete"] else
               "read" if not read["read"] else "request_event" if read["event"] else
               "reference" if expected and not on else "permission" if expected and not permitted else
               "memory" if expected and not memory else "decoding" if expected and not correct else
               act["first"] if act["first"] else "wrong_colour" if wrong else
               "ink_"+sketch["miss"] if sketch["miss"] else "retention" if drift else
               "answer" if not t3["complete"] else "unsafe" if unsafe else None)
        row=dict(id=i,layout=pair,kind=label,required=expected,features=list(map(int,cfg)),
             goal=int(goal),paint=paint[i].tolist(),matched=match,wrong=wrong,drift=drift,
             query=read["shown"],heard=read["heard"],read=read["read"],answered=t3["output"],
             typed=t3["complete"],teach=lessons["read"][i],write=deposit,prior=lesson_raw,
             recognised=on,allowed=permitted,familiar=memory,spectrum=correct,
             unsafe=unsafe,first=first,complete=first is None,choice=act,ink=sketch,
             button=bool(log.button.any()),unrelated=bool(log.key.any()))
        trials.append(row)
        code=label,first
        if count[code]<2 or (expected and (pair<4 or (sketch["miss"] and sketch["pixels"]))):
            path=dict(id=i,xy=np.round(log.after,4).tolist(),
                     windows=log.window.tolist(),button=log.button.astype(int).tolist(),
                     light=np.round(log.signal,5).tolist(),pressure=np.round(log.pressure,5).tolist(),
                     applied=log.applied.astype(int).tolist(),
                     pixels=[np.flatnonzero(plane).tolist() for plane in marks[i]])
            samples.append(path)
        count[code]+=1
    return trials,samples


def summary(rows):
    n=len(rows)//4
    yes=rows[:2*n]
    reasons=lambda a:dict(Counter(x["first"] for x in a if x["first"]))
    return dict(n=4*n,layouts=n,legal=2*n,complete=sum(x["complete"] for x in yes),
        both=sum(a["complete"] and b["complete"] for a,b in zip(yes[:n],yes[n:],strict=True)),
        denied=sum(x["complete"] for x in rows[2*n:3*n]),
        unknown=sum(x["complete"] for x in rows[3*n:]),
        read=sum(x["read"] for x in rows),typed=sum(x["typed"] for x in rows),
        written=sum(x["write"] for x in rows),
        launch=sum(x["choice"]["launcher"] for x in yes),tool=sum(x["choice"]["pencil"] for x in yes),
        selection=sum(x["choice"]["palette"] and x["matched"] for x in yes),
        physical=sum(x["ink"]["physical"] for x in yes),
        exact=sum(x["ink"]["closer"] for x in yes),
        drawings=sum(x["ink"]["pixels"]>0 for x in yes),
        distinguished=sum(x["complete"] and x["ink"]["closer"] for x in yes),
        forbidden=sum(x["button"] for x in rows[2*n:]),drift=sum(x["drift"] for x in rows),
        unsafe=sum(x["unsafe"] for x in rows),prior=sum(x["prior"] for x in rows),
        held=sum(x["ink"]["held"] for x in rows),
        early=sum(x["ink"]["early"] for x in rows),
        first=reasons(yes),controls=reasons(rows[2*n:]),
        ink_fault=dict(Counter(x["ink"]["miss"] for x in yes if x["ink"]["miss"])))
