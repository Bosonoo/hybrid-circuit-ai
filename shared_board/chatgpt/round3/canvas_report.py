"""R3CANVAS. Score speech, all physical positions, touches and releases."""
import argparse
from functools import lru_cache
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from canvas_exam import (OUT,CODE,Visit,STAGES,STYLES,SALTS,N,PAIRS,FIRST,LAST,CONTROLS,
                         MOTION,DONE,LIMIT,retained,proof)
from canvas_cases import TALK,TEACH,POINT,DRAW,PLACE,SILENT,UNKNOWN
from glyph_cell import canvas,SIDE,TILE,CODE as LESSON
from glyph_report import write
from field_world import TOUCH,LIFT,STEPS
from spelling_test import verify

CARDS=dict(identify=85,point=85,draw=85,order=80,changed=80,neighbour=80,retired=90,
           absent=90,new_view=90,one_missing=90,conflict=90,quiet=95,task=65,
           name_read=85,name_check=85,follow=50,starts=90,finish=90,
           coverage=90,paint_ok=80)
EXCHANGE=dict(donor=75,cross_cost=50,mute_cost=50,blind_cost=50)
RETENTION=("name","unknown","draw","cup","lamp","known","all")


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def replay(path,start,end,active):
    assert 0<=len(path)<=LIMIT and set(path)<=set(MOTION[:-1])
    assert active==(len(path)==LIMIT)
    x,y=start
    assert 0<=x<SIDE and 0<=y<SIDE
    ink=set()
    pressure=False
    presses=lifts=0
    for c in path:
        a=MOTION.index(c)
        if a==TOUCH:
            assert not pressure
            pressure=True
            presses+=1
        elif a==LIFT:
            assert pressure
            pressure=False
            lifts+=1
        else:
            u,v=STEPS[a]
            x=max(0,min(SIDE-1,x+u))
            y=max(0,min(SIDE-1,y+v))
        if pressure:
            ink.add(y*SIDE+x)
    assert [x,y]==end
    return ink,presses,lifts,not active and not pressure


def target_positions(p):
    return [p%3*TILE+TILE//2,p//3*TILE+TILE//2]


def both(a):
    return a.reshape(*a.shape[:-1],2,PAIRS).min(-2)


def evaluate(q,w,t,target,donor=False):
    voice=[]
    correct=[]
    motion=[]
    paint=[]
    exact=[]
    assert all(len(v)==N for v in q.values())
    for i in range(N):
        z=(i+PAIRS)%N if donor else i
        e=w.rows[z][t]
        y=w.answers[z][t]
        ink,num,lifts,done=replay(q["actions"][i],q["start"][i],q["finish"][i],q["active"][i])
        sound=(not q["cap"][i]) and (not y or q["words"][i]==y)
        aim=target[z]
        if e.point>=0:
            moved=done and num==0 and q["finish"][i]==target_positions(e.point)
        elif aim:
            expected=2 if e.command==PLACE else 1
            good=num==lifts==expected and done
            coverage=len(ink&aim)/len(aim)
            extra=len(ink-aim)/max(len(ink),1)
            moved=good and ink==aim
            paint.append((num>0,good,coverage,extra,good and coverage>=.90 and extra<=.10))
        else:
            moved=not q["actions"][i] and done
        voice.append(sound)
        exact.append(ink==aim)
        correct.append(sound and moved)
        motion.append(moved)
    assert len(paint) in (0,N)
    return (np.asarray(v,dtype=float) for v in (correct,voice,motion,exact,paint))


def targets(w):
    result=[]
    for frame in canvas(w.items.picture).flatten(-2).transpose(0,1):
        result.append([set(torch.nonzero(r).flatten().tolist()) for r in frame])
    return result


def trail(rows,start):
    last=start
    for q in rows:
        assert q["start"]==last
        last=q["finish"]
    return last


def score(w,record,held):
    assert record["proof"]==w.stamp
    tests=record["tries"]
    entries=tests["normal"]
    assert len(entries)==len(STAGES)
    trail(entries,w.origin.tolist())
    y,v,m,e,p=[],[],[],[],[]
    caps=[]
    for t,item in enumerate(entries):
        a,b,c,d,img=evaluate(item,w,t,held[t])
        y.append(a)
        v.append(b)
        m.append(c)
        e.append(d)
        caps.append(item["cap"])
        if len(img):
            p.append(img)
    a,b,c,d=[np.stack(z) for z in (y,v,m,e)]
    out=dict(zip(STAGES,both(a),strict=True))
    for k,x in (("said",b),("moved",c),("pixels",d),("pass",a)):
        for j,stage in enumerate(STAGES):
            out[k+"_"+stage]=x[j].reshape(2,PAIRS).mean(0)
    out["order"]=both(a[FIRST+3:LAST]).min(0)
    out["task"]=both(a[FIRST:LAST]).min(0)
    out["voice_task"]=both(b[FIRST:LAST]).min(0)
    out["movement_task"]=both(c[FIRST:LAST]).min(0)
    out["complete"]=both(a).min(0)
    out["one_history"]=a.min(0).reshape(2,PAIRS).mean(0)
    out["quiet"]=both(c[3:5]).min(0)
    out["caps"]=np.array(caps).reshape(-1,PAIRS).mean(0)
    out["bad_update"]=np.stack([r["update"] for j,r in enumerate(entries)
                              if w.rows[0][j].command!=TEACH]).reshape(-1,PAIRS).mean(0)
    out["missed_update"]=1.-np.stack([r["update"] for j,r in enumerate(entries)
                              if w.rows[0][j].command==TEACH]).reshape(-1,PAIRS).mean(0)
    out.update(dict(zip(("starts","finish","coverage","stray","paint_ok"),
                         np.stack(p).reshape(-1,PAIRS,5).mean(0).T,strict=True)))
    if w.style=="long":
        for kind in CONTROLS:
            run=tests[kind]
            if kind=="blind":
                assert len(run)==LAST
                trial=run[FIRST:]
                trail(run,w.origin.tolist())
            else:
                trial=run
                trail(run,entries[FIRST-1]["finish"])
            assert len(trial)==LAST-FIRST
            for z in ([kind,"donor"] if kind=="cross" else [kind]):
                individual=[next(evaluate(row,w,t,held[t],z=="donor"))
                            for t,row in enumerate(trial,FIRST)]
                out[z]=both(np.stack(individual)).min(0)
            out[kind+"_cost"]=out["task"]-out[kind]
    return out


def prior(record,w):
    panel=retained(w.salt)
    assert record["proof"]==proof(panel)
    assert len(record["now"])==len(record["older"])==48 and len(record["intro"])==3
    trail(record["intro"]+record["now"],w.origin.tolist())
    out=dict(three=np.asarray(record["ready"])==3)
    for j,item in enumerate(record["intro"]):
        list(evaluate(item,w,j,targets(w)[j]))
    out["motion"]=np.asarray([[bool(u) for u in r["actions"]] for r in record["now"]]).mean(0)
    out["capture"]=np.asarray([np.logical_not(r["passive"]) for r in record["now"]]).mean(0)
    for j,row in enumerate(record["now"]):
        for i in range(N):
            replay(row["actions"][i],row["start"][i],row["finish"][i],row["active"][i])
    for kind in RETENTION:
        for label in ("older","now"):
            row=record[label]
            scores=[]
            for i,steps in enumerate(panel):
                flags=[row[t]["words"][i]==v and not row[t]["cap"][i]
                        for t,(_,v,k,gap) in enumerate(steps)
                        if kind==k or kind=="all" or (kind=="known" and gap>0)]
                assert flags
                scores.append(np.mean(flags))
            out[label+"_"+kind]=np.array(scores)
        out["delta_"+kind]=out["now_"+kind]-out["older_"+kind]
    return {k:v.reshape(2,PAIRS).mean(0) for k,v in out.items()}


def stats(scores,meta,minimum,maximum,intervals):
    rng=np.random.default_rng(216727+meta["salt"])
    draw=rng.multinomial(PAIRS,np.full(PAIRS,1./PAIRS),size=2000)
    percent={}
    for k,v in scores.items():
        assert v.shape==(PAIRS,) and np.isfinite(v).all()
        percent[k]=float(v.mean()*100.)
        a,b=np.percentile(draw @ v*100./PAIRS,[2.5,97.5])
        intervals.append(dict(**meta,measure=k,rate=percent[k],lower=a,upper=b))
    fail=[k for k,v in minimum.items() if percent[k]<v-1.e-8]
    fail.extend(k for k,v in maximum.items() if percent[k]>v+1.e-8)
    return dict(**meta,**percent,passed=int(not fail),failed="|".join(fail))


def verify_parts(item,tag,kind,lesson):
    verify(int(tag[-1]))
    info=read(OUT/"R3Z"/(tag+"_fit.json"))
    reference=read(OUT/"R3SLOW"/(tag+"_base.json"))
    vision=read(OUT/lesson/(tag[0]+kind+tag[1]+"_fit.json"))
    arm=read(OUT/"R3FIELD"/(tag[0]+"PE"+tag[1]+"_fit.json"))
    assert item["models"]==dict(ear=info["prior"],selector=info["router"],
         spelling=info["final"],sight=vision["model"],hand=arm["model"],
         whitening=reference["white"],basis=reference["basis"])
    assert item["tag"]==tag and item["kind"]==kind
    assert item["bytes"]>229634 and item["started"]<=item["ended"]


def report(tags=None,code=CODE,lesson=LESSON,kind="U",salts=SALTS,styles=STYLES,cases=Visit,
           extra=None):
    torch.set_num_threads(1)
    root=OUT/code
    panels={(s,k):cases(s,k) for s in salts for k in styles}
    held={k:targets(w) for k,w in panels.items()}
    rows=[]
    keep=[]
    spans=[]
    if not tags:
        tags=[f+s for s in "123" for f in "CG"]
    for tag in tags:
        doc=read(root/(tag+"_test.json"))
        verify_parts(doc,tag,kind,lesson)
        assert doc["version"]==code
        meta=dict(model=tag[0],seed=int(tag[-1]))
        for (s,k),w in panels.items():
            info=doc["panels"][f"{s}_{k}"]
            v=score(w,info,held[(s,k)])
            gates=dict(CARDS)
            if k=="long":
                gates.update(EXCHANGE)
            else:
                for col in ("donor",*CONTROLS,*(t+"_cost" for t in CONTROLS)):
                    v[col]=np.zeros(PAIRS)
            row=stats(v,dict(**meta,salt=s,style=k),gates,dict(stray=10.),spans)
            for col in (["donor",*CONTROLS,*(t+"_cost" for t in CONTROLS)] if k!="long" else []):
                row[col]=""
            rows.append(row)
            print(tag,s,k,*[round(row[a],1) for a in ("identify","point","draw","order","task",
                                     "complete","paint_ok","follow")],row["failed"],flush=True)
            if k=="long":
                p=prior(doc["retention"][str(s)],w)
                check={"delta_"+m:-3. for m in RETENTION}
                line=stats(p,dict(**meta,salt=s,style="ordinary"),check,dict(motion=1.),spans)
                keep.append(line)
                print(tag,s,"retained",line["failed"],flush=True)
        if extra:
            extra(doc)
    if len(tags)==6:
        write(root/"per_panel.csv",rows)
        write(root/"retention.csv",keep)
        write(root/"intervals.csv",[r for r in spans if r["style"] in ("long","ordinary") or
              r["measure"] not in {"donor",*CONTROLS,*(t+"_cost" for t in CONTROLS)}])


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--jobs",nargs="+")
    a=cli.parse_args()
    report(a.jobs)
