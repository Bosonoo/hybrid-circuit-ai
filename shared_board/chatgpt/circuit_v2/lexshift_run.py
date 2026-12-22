"""LEXSHIFT. Frozen controller interventions on SOURCEBOOK. No weight update."""
from pathlib import Path
from functools import lru_cache
from collections import defaultdict
import sys
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import sourcebook_run as src
from sourcebook_run import task,body,judge,alg,read,keep,digest

PANELS=("values","ask","both","late")
WAYS=("raw","word","length","both","frame","full","mask")
NAMES={w:task.NAMES[i%len(task.NAMES)] for i,w in enumerate(task.FRESH)}


def vocabulary():
    text=[*task.NAMES,*task.INTRO,*task.LAST,*task.PAPER,*task.FILL,*sum(task.STUDY,()),
          *sum(task.TRAIN,())]
    return {w.lower() for t in text for w in body.symbols(t)}


ACTIVE=vocabulary()


@lru_cache(maxsize=5000)
def view(line,way):
    feat,v=body.surface(line)
    if way!="raw":
        for k,w in enumerate(body.symbols(line)):
            if w in NAMES and way in ("word","both","full"):
                feat[k,:32]=body.signature(NAMES[w])
            if w in NAMES and way in ("length","both","full"):
                feat[k,34]=len(NAMES[w])/16.
            if way=="mask" and w.lower() not in ACTIVE:
                feat[k,:32]=0.
    return feat,v


def inputs(lines,way):
    return tuple(torch.from_numpy(np.stack(z)) for z in zip(*(view(t,way) for t in lines)))


def decoded(matrix):
    return [tuple(body.letters(z) for z in m) for m in matrix.numpy()]


@torch.inference_mode()
def test(net,tasks,way,orig):
    state=net.empty(len(tasks))
    for k,lines in enumerate(zip(*(t.history for t in tasks),strict=True)):
        if not k and way in ("frame","full"):
            lines=[task.INTRO[(j//2)%len(task.INTRO)].format(body.symbols(t)[0]) for j,t in enumerate(lines)]
        x,v=inputs(lines,way)
        state,_,_=net.tick(x,v,body.OWNER if k else body.SELF,state)
        if not k:
            opening=decoded(state.values)
    last=decoded(state.values)
    s=judge.unfold(state,5)
    qs=[q for item in tasks for q in item.questions]
    cues,_=inputs(qs,way)
    p=net.decide(net.sense(cues)[0],s)
    choice=net.route(p)
    answer=torch.bmm(p[:,None,2:],s.values).squeeze(1)
    use=(choice==1).nonzero().flatten().tolist()
    if use:
        f,value=inputs([tasks[j//5].shown for j in use],way)
        answer[use]=net.inspect(f,value)
    texts=[body.letters(v) if k else "" for k,v in zip(choice.tolist(),answer.numpy(),strict=True)]
    items=[]
    for j,t in enumerate(tasks):
        r={"deposited":int(t.target[0] in opening[j]),"kept":int(t.target[0] in last[j]),
           "present":int(t.target[1] in last[j]),"offered":int(t.target[2] in last[j]),
           "readings":int((choice[j*5:j*5+5]==1).sum())}
        for n,k in enumerate(judge.FIELDS):
            m=j*5+n
            r[k]=int(texts[m]==t.target[n] and (n!=3 or int(choice[m])==1))
        r["history"]=int(all(r[k] for k in judge.FIELDS))
        r["correct_adopt"]=int(j%2==1)*r["current"]
        r["correct_keep"]=int(j%2==0)*r["current"]
        if way=="raw":
            for k in (*judge.FIELDS,"history"):
                assert r[k]==orig[j][k],(j,k)
        items.append(r)
    out=[]
    for j in range(0,len(tasks),2):
        pair=int(items[j]["history"] and items[j+1]["history"])
        was=int(orig[j]["history"] and orig[j+1]["history"])
        y={k:items[j][k]+items[j+1][k] for k in items[j]}
        out.append(dict(pair=j//2,correct=pair,repair=pair*(1-was),loss=was*(1-pair),**y))
    return out


def config(p):
    meta=read(p/"settings.json")
    assert meta==src.config(meta["seed"],meta["kind"]) and task.check()==src.LOCK
    fit=read(p/"fit.json")
    result=read(p/"result.json")
    assert src.verify(p,fit,result)==read(p/"restart.json")
    assert all(w.lower() not in ACTIVE for w in task.FRESH)
    return dict(source=digest(p/"restart.json"),program=digest(Path(__file__)),weights=fit["weights"],
              panels=list(PANELS),modes=list(WAYS),seed=meta["seed"],kind=meta["kind"],lock=src.LOCK)


def directory(h,seed,kind):
    return h/("v2lexshift"+kind+str(seed))


def aggregate(data):
    rows=[]
    for panel in PANELS:
        for way in WAYS:
            block=data[panel][way]
            assert [r["pair"] for r in block]==list(range(task.PAIRS))
            rows.append(dict(panel=panel,way=way,n=len(block),**{k:sum(r[k] for r in block)
                                              for k in block[0] if k!="pair"}))
    index={(r["panel"],r["way"]):r for r in rows}
    mask=all(index[q,"mask"]["repair"]-index[q,"mask"]["loss"]>=10 and index[q,"mask"]["loss"]<=3
             for q in ("values","ask"))
    return dict(summary=rows,mask=int(mask))


def run(h,seed,stage):
    assert sys.flags.isolated and not sys.flags.optimize and stage in ("first","restore")
    src.configure()
    for kind in ("circuit","gru"):
        p=src.directory(h,seed,kind)
        dest=directory(h,seed,kind)
        dest.mkdir(exist_ok=True)
        seal=keep(dest/"settings.json",config(p))
        original=read(p/"result.json")["results"]
        net=src.restore(p,seed,kind,read(p/"fit.json"))
        data={}
        for panel in PANELS if stage=="first" else reversed(PANELS):
            tasks=task.held(panel)
            data[panel]={m:test(net,tasks,m,original[panel]) for m in WAYS}
        out=dict(config=seal,rows=data,**aggregate(data))
        result=dest/"result.json"
        if stage=="restore":
            assert out==read(result)
        receipt=keep(result,out)
        if stage=="restore":
            keep(dest/"restart.json",dict(result=receipt))
        print(seed,kind,stage,[[r["correct"] for r in out["summary"] if r["panel"]==u] for u in PANELS])


if __name__=="__main__":
    run(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3])
