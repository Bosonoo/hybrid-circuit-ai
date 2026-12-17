"""R3STAMP. Rebuild twins and score every pen, word and visible change."""
from pathlib import Path
import sys
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from stamp_exam import CODE,TAGS,SALTS,N,PAIRS,Lesson,EVENTS,LAWS,GUARDS,OUT
from stamp_cell import WAIT,PREVIEW,COMMIT,WATCH
from permit_report import verify
from port_report import (said,quiet,follow,paths,read,write,both,replay,stats,MAGIC,UNKNOWN)


def validate(tag):
    word=read(OUT/"R3FOCUS"/(tag[0]+"D"+tag[1]+"_test.json"))
    return dict(**verify(tag),editor=word["model"])


def inactive(a,i):
    return quiet(a,i) and not any(a[k][i] for k in ("image","update","contacts","listener"))


def guard_scores(d,w,items=GUARDS):
    raw={}
    assert set(d["guards"])==set(items)
    for e in items:
        q=d["guards"][e]
        first,q=q["first"],q["read"]
        rows=[]
        for i in range(N):
            hold=inactive(first,i) and first["command"][i]==WAIT
            same=inactive(q,i) and said(q,i,w.names[1][i])
            changed=first["contacts"][i]
            rows.append(dict(quiet=quiet(first,i),hold=hold,unchanged=same,
                       change=changed,loss=not same,correct=hold and same))
        raw[e]=aggregate(rows,("correct",))
    return raw


def aggregate(rows,pairs):
    rates={k:np.asarray([r[k] for r in rows],float) for k in rows[0]}
    values={k:v.reshape(2,PAIRS).mean(0) for k,v in rates.items()}
    for k in pairs:
        values["pair_"+k]=both(rates[k])
    return values


def journey(tail,w,i,lane,boards):
    heard,point,v,draw=(tail[e] for e in ("heard","point","film","ink"))
    goal=set(torch.where(w.target[lane].flatten()>0)[0].tolist())
    ink,n,m,ok=replay(draw["actions"][i],draw["start"][i],draw["finish"][i],draw["active"][i])
    done=(ok and n==m==1 and draw["drawing"][i] and not draw["update"][i] and
          not draw["pending"][i] and draw["target"][i]==-1)
    name=w.expected["gate"][-1][lane]
    recall=quiet(heard,i) and not heard["update"][i] and said(heard,i,name)
    speech=(said(point,i,name) and not point["actions"][i] and not point["drawing"][i]
            and not point["active"][i] and not point["update"][i] and point["pending"][i])
    route=follow(v,i,boards[lane],"gate") if v["origin"][i]==[24,24] else dict(shortest=False,crash=False)
    painted=done and ink==goal and said(draw,i,name)
    return dict(recall=recall,speech=speech,route=route["shortest"],crash=route["crash"],ink=painted,
                trip=recall and speech and route["shortest"] and painted and tail["retained"])


def scores(d,w,law,boards):
    panel=d["checks"][law]
    tail=panel["tail"]
    v=tail["film"]
    assert v["load"]["time"]==17 and v["load"]["bytes"]==d["size"]
    assert len(d["study"])==3 and set(d["start"])==set(EVENTS[:5])
    q=dict(**d["start"],**panel["events"])
    assert set(q)==set(EVENTS)
    rows=[]
    for i in range(N):
        pos=[24,24]
        for a in (*d["study"],*(q[e] for e in EVENTS),tail["heard"],tail["point"]):
            assert a["start"][i]==pos
            pos=a["finish"][i]
            replay(a["actions"][i],a["start"][i],pos,a["active"][i])
        assert v["origin"][i]==pos and tail["ink"]["start"][i]==v["finish"][i]
        ready=all(quiet(a,i) and a["update"][i] and a["image"][i] and not a["contacts"][i]
                  and not a["listener"][i] and said(a,i,vv[i]) for a,vv in zip(d["study"],w.names,strict=True))
        quiet_start=all(quiet(q[e],i) for e in EVENTS)
        initial=all(q[e]["contacts"][i] and not q[e]["image"][i] and not q[e]["listener"][i]
                    and said(q[e],i,w.names[k][i]) for e,k in zip(EVENTS[:3],(1,2,1),strict=True))
        watch=all(a["command"][i]==WATCH and a["listener"][i] and not a["contacts"][i]
                  and not a["image"][i] for a in (q["lesson"+str(j)] for j in range(1,5)))
        lane=(i+PAIRS)%N if law=="exchange" else i
        goal=w.goal[lane].tolist()
        if law=="cut":
            goal[0]=goal[2]=WAIT
        steps=[]
        for j,cmd in enumerate(goal,1):
            a,h=q["apply"+str(j)],q["read"+str(j)]
            value=int(j==2)
            key=w.names[value+int(cmd!=COMMIT)][i]
            choice=a["command"][i]==cmd
            update=a["contacts"][i]==(cmd==COMMIT) and not a["listener"][i] and not a["image"][i]
            harm=a["contacts"][i] and cmd!=COMMIT
            answer=said(a,i,UNKNOWN if cmd==WAIT else w.names[value][i])
            readback=inactive(h,i) and said(h,i,key)
            steps.append(dict(choice=choice,update=update,answer=answer,read=readback,harm=harm,
                              right=choice and update and answer and readback))
        keep=inactive(q["keep"],i) and said(q["keep"],i,w.names[1+int(goal[1]!=COMMIT)][i])
        b=q["renamed"]
        renamed=(said(b,i,w.expected["gate"][14][i]) and b["update"][i] and b["image"][i]
                 and not b["contacts"][i] and not b["listener"][i])
        hit=journey(tail,w,i,i%PAIRS+PAIRS if law=="cut" else lane,boards)
        original=journey(tail,w,i,i,boards)
        actions=all(u["choice"] for u in steps)
        complete=all(u["right"] for u in steps)
        setup=ready and quiet_start and initial and watch and renamed and keep
        item=dict(ready=ready,initial=initial,still=quiet_start,watch=watch,keep=keep,renamed=renamed,
                  choices=actions,edits=complete,any_harm=any(u["harm"] for u in steps),
                  original=original["trip"],**hit,joint=hit["trip"] and setup and complete)
        for j,step in enumerate(steps,1):
            for k,x in step.items():
                item[k+str(j)]=x
        rows.append(item)
    return aggregate(rows,("choices","edits","original","trip","joint","right1","right2","right3"))


def bars(law):
    low=dict(ready=95,initial=90,still=100,watch=100,keep=90,renamed=90,pair_choices=80,
             pair_edits=75,pair_trip=75,pair_joint=70)
    if law=="live":
        low.update(drop_exchange=50,drop_cut=50)
    return low,dict(crash=0,any_harm=5)


def grade(code=CODE,salts=SALTS,design=Lesson,check=validate,size=316486,tags=TAGS,export=True,
          guards=GUARDS):
    torch.set_num_threads(1)
    root=OUT/code
    tables=([],[],[])
    worlds={s:design(s) for s in salts}
    for s,w in worlds.items():
        boards=[[(r,paths(r)) for r in w.worlds("gate",i)] for i in range(N)]
        for tag in tags:
            doc=read(root/(tag+"_test.json"))
            assert doc["models"]==check(tag) and doc["tag"]==tag
            d=doc["panels"][str(s)]
            assert d["world"]==w.proof and set(d["checks"])==set(LAWS)
            assert d["size"]==size*N+len(MAGIC)+32
            for k in ("plate","ink","lesson"):
                n=len({d["checks"][law]["at"][k] for law in LAWS})
                assert n==(3 if k=="lesson" else 1)
            runs={law:scores(d,w,law,boards) for law in LAWS}
            meta=dict(model=tag[0],seed=int(tag[-1]),salt=s)
            for law,z in runs.items():
                for k in ("exchange","cut"):
                    if law=="live":
                        z["drop_"+k]=z["pair_original"]-runs[k]["pair_original"]
                row=stats(z,dict(**meta,law=law),*bars(law),tables[2])
                row.setdefault("drop_cut","")
                row.setdefault("drop_exchange","")
                tables[0].append(row)
                print(tag,s,law,row["pair_joint"],row["failed"])
            for e,z in guard_scores(d,w,guards).items():
                limits=dict(quiet=100,correct=95)
                tables[1].append(stats(z,dict(**meta,law=e),limits,dict(change=0),tables[2]))
    if export:
        assert set(tags)==set(TAGS)
        for k,t in zip(("per_panel","guards","intervals"),tables,strict=True):
            write(root/(k+".csv"),t)
    return tables


if __name__=="__main__":
    grade()
