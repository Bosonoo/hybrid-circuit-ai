"""ENDPAPER. Pause the same draft without adding questions to its history."""
from collections import Counter
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import scriptorium_cases as book
from midstream_cases import exact,STEP,LIMIT
from scriptorium_cases import signature,transfer,COURSES,PANEL,PARENTS,N

AT=(32,256,1024,4096)
FIELDS=("name","object","job")
DOUBLES=(0,1)


def lock():
    assert (STEP,LIMIT)==(AT[0],AT[-1])
    assert N==12 and set(COURSES)=={"open","early"}
    assert all(set(book.questions(k))==set(FIELDS) for k in PANEL)
    return signature([book.lock(),AT,FIELDS,DOUBLES,"endpaper",12,3,2,75])


def wanted(panel,t,b):
    return dict(name=book.named(panel,t,b),object=t["item"],job=t["job"])


def observed(t,d,panel,answers,b):
    target=wanted(panel,t,b)
    n=len(b["story"]["ids"])
    length=n+int(b["story"]["reason"]=="end")
    assert 1<=length<=LIMIT
    obs=dict(panel=panel,j=t["j"],draw=d,transfer=int(transfer(panel)),
            valid=int(bool(target["name"])),finish=int(length<=LIMIT and b["story"]["reason"]=="end"),
            pieces=n,story=signature(b),eligible=int(bool(target["name"]) and length>1024))
    for step in AT:
        obs["live"+str(step)]=int(length>step or (n==step and not obs["finish"]))
        for k in FIELDS:
            r=answers[str(step)][k][t["j"]]
            obs[k+str(step)]=exact(r,target[k])
            obs["stop_"+k+str(step)]=int(r["reason"]=="end")
            obs["same_"+k+str(step)]=int(r==b[k])
            obs["hash_"+k+str(step)]=signature(r)
            if length<=step or step==LIMIT:
                assert r==b[k],(k,t["j"],step)
    return obs


def compare(rows,k,left,right):
    x=k+str(left)
    y=k+str(right)
    counts=Counter((u[x],u[y]) for u in rows)
    kept=counts[1,1]
    repaired=counts[0,1]
    lost=counts[1,0]
    miss=counts[0,0]
    assert kept+repaired+lost+miss==len(rows)
    return dict(start=left,end=right,target=k,n=len(rows),before=kept+lost,after=kept+repaired,
              kept=kept,lost=lost,repaired=repaired,wrong_both=miss,loss=lost-repaired)


def group(rows):
    yield "all",rows
    yield "transfer",[r for r in rows if r["transfer"]]
    yield "development",[r for r in rows if not r["transfer"]]
    for panel in PANEL:
        yield panel,[r for r in rows if r["panel"]==panel]
    yield "eligible",[r for r in rows if r["transfer"] and r["eligible"]]
    yield "still_writing",[r for r in rows if r["eligible"]]


def report(rows):
    return [dict(section=g,**compare(r,k,x,y))
            for g,r in group(rows) for k in FIELDS for i,x in enumerate(AT) for y in AT[i+1:]]


def gate(rows):
    group0=[r for r in rows if r["transfer"] and r["eligible"]]
    a=compare(group0,"object",32,256)
    b=compare(group0,"object",256,LIMIT)
    c=compare(group0,"object",32,LIMIT)
    assert a["loss"]+b["loss"]==c["loss"]
    n=len(group0)
    both=[r for r in group0 if r["name32"] and r["object32"]]
    kept=[sum(r[k+str(LIMIT)] for r in both) for k in ("name","object")]
    m=sum(r["job32"]==0 for r in group0)
    enough=n>=12
    return dict(n=n,covered=int(enough),from_both=len(both),kept_name=kept[0],
          kept_object=kept[1],name_better=int(kept[0]>kept[1]),early=a["loss"],
          late=b["loss"],loss=c["loss"],job_bad=m,job_initial=int(n>0 and 4*m>=3*n),
          early_dominant=int(a["loss"]>=b["loss"]+2),
          late_dominant=int(b["loss"]>=a["loss"]+2),
          loss_criterion=int(enough and c["loss"]>=3))
