"""PLACEMARK. Fit a decision about one visible inspection. No writer or optical refit."""
from pathlib import Path
import sys
import time
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import placemark_cell as cell
import placemark_measure as exam
import frontispiece_run as before
from frontispiece_run import (task,archive,source,lab,N,read,digest,PARENTS,signature,body)
from midstream_cases import exact
from limelight_cases import ask

LEARN=("fresh","carry")
CODE=tuple(dict.fromkeys(("placemark_cell","placemark_measure","placemark_run",
                     "resonance_cell",*before.CODE)))


def folder(h,a,i):
    return h/("v2placemark"+a+str(i))


def queries(k):
    return [ask(k,j*2) for j in range(N)]


def seal():
    assert all(not set(queries(k))&set(task.questions(k)) for k in task.FIELDS)
    return signature([task.seal(),LEARN,cell.TARGETS,cell.FIT,cell.ROUTES,
                   {k:queries(k) for k in task.FIELDS}])


def config(h,a,i,get=read):
    p=before.folder(h,a,i)
    assert get(p/"settings.json")==before.config(h,a,i,get)
    assert get(p/"restart.json")==before.proof(p,get(p/"result.json"))
    return dict(actor=a,seed=i,parent=digest(p/"restart.json"),study=seal(),price=cell.COST,
            ridge=cell.RIDGE,word=cell.W,extra=cell.SIZE,shuffle=cell.SEED+i,
            torch=str(torch.__version__),numpy=str(np.__version__),
            code={name:digest(Path(__file__).with_name(name+".py")) for name in CODE})


def prepare(h,a,i,v,d,world):
    writer,light,tiles,coeff=world
    block,z,docs,pages,_=archive.sources(h,a,i,"open",v,d)
    history=[cell.history(writer,books) for books in docs]
    source_use=source.traces(writer,source.relay.rc.alphabet(),docs)
    assert [s[2] for s in source_use]==pages
    return block,z,docs,history,source_use,source.Display(light,tiles,d,pages)


def problem(world,state,questions,marks,signed,d):
    writer,light,tiles,coeff=world
    stage,earlier,alignment,guess,effort=body.consider(writer,state,questions,marks[d][0],coeff)
    topic=cell.topic(writer.field.read.__self__,stage[2])
    scores=[cell.compare(z,guess) for z in signed]
    return stage,earlier,topic,scores[d],scores[1-d],effort


def branch(w,stage,page,take):
    examine=source.fingerprint(stage[1])
    out=before.present(w,stage,page,"own",take)
    assert source.fingerprint(stage[1])==examine
    return out[0]


def lessons(h,a,i,world):
    q=[]
    s=[]
    keys=[]
    records=[]
    for v in LEARN:
        for d in (0,1):
            block,z,docs,signed,marks,page=prepare(h,a,i,v,d,world)
            start=source.src.key(z)
            for k in task.FIELDS:
                words=queries(k)
                stage,early,u,m,other,effort=problem(world,z[1],words,marks,signed,d)
                q.append(u)
                s.append(m)
                y=branch(world[0],stage,page,np.ones(N,dtype=bool))
                n=branch(world[0],stage,page,np.zeros(N,dtype=bool))
                goals=task.targets(v,docs)[d]
                for j,x in enumerate(goals):
                    wanted=x[k]
                    viewed=exact(y[j],wanted)
                    closed=exact(n[j],wanted)
                    keys.append(k)
                    records.append(dict(panel=v,draw=d,j=j,task=k,eligible=int(bool(wanted)),
                        direct=closed,granted=viewed,utility=viewed-closed,first=float(m[j,0]),
                        final=float(m[j,1]),topic=signature(u[j].tolist()),cue=signature(words[j]),
                        closed=signature(n[j]),seen=signature(y[j])))
                assert start==source.src.key(z)
    q=np.concatenate(q)
    s=np.concatenate(s)
    target=np.asarray([x["utility"] for x in records],dtype=np.float64)
    return cell.learn(q,s,keys,target,i),records


def record(x,old,view,mode,level,switched,replaced,raw,other):
    take=int(level>0)
    basic=old["direct"]
    value=old["granted"] if take else basic
    repaired=value*(1-basic)
    control="own" if take else "denied"
    base=raw["timely",control]
    z=dict(old,mode=mode,drive=float(level),first=float(x[0]),final=float(x[1]),
       peer_first=float(other[0]),peer_final=float(other[1]),look=take,
       utility=old["granted"]-basic,selected=value,repaired=repaired,spoiled=basic*(1-value),
       strong=repaired*old["partner"]*(1-old["blank"]),changed=switched,flipped=replaced,
       lost_forced=value*(1-old["granted"]),extra_forced=old["granted"]*(1-value),
       trial=base["internal"],fresh=base["seen"],local=raw["local","own"]["ok"] if take else basic,
       prior=raw["prior","own"]["ok"] if take else basic,choice=base["word"])
    if mode=="full":
        assert base["word"]==signature(view)
    if mode=="early":
        assert old["selected"]==value and old["look"]==take
    return z


def transfer(h,a,i,v,d,world,weights):
    block,z,docs,signed,marks,page=prepare(h,a,i,v,d,world)
    start=source.src.key(z)
    # Run before loading any scored sibling reply.
    pending=[]
    for k in task.FIELDS:
        words=task.questions(k)
        stage,early,u,m,other,effort=problem(world,z[1],words,marks,signed,d)
        scores=cell.control(weights,u,m,other,early)
        out=branch(world[0],stage,page,scores["full"]>0.)
        assert start==source.src.key(z)
        pending.append((k,words,effort,out,scores,m,other))
    root=before.folder(h,a,i)
    packet=read(root/(v+str(d)+".json"))
    assert read(root/"result.json")==before.finish(read(root/"settings.json"),
                [read(root/(panel+str(side)+".json")) for panel in task.PANELS for side in (0,1)])
    rows={(x["task"],x["j"]):x for x in packet["cases"]}
    answers={(x["task"],x["j"],x["mode"],x["path"]):x for x in packet["outcomes"]}
    results=[]
    for k,words,effort,out,scores,m,other in pending:
        for j in range(N):
            raw={(mode,path):answers[k,j,mode,path] for mode in task.MODES
                  for path in (task.PATHS if mode=="timely" else task.SHORT)}
            prior=rows[k,j]
            assert prior["question"]==signature(words[j]) and prior["effort"]==effort[j]
            assert abs(prior["drive"]-scores["early"][j])<1.e-10
            for key,drive in scores.items():
                look=drive[j]>0.
                changed=int(look!=(scores["peer"][j]>0.)) if key=="full" else 0
                flipped=int(look!=(scores["reverse"][j]>0.)) if key=="full" else 0
                results.append(record(m[j],prior,out[j],key,drive[j],changed,flipped,raw,other[j]))
    return results


def fit_record(cfg,weights,records):
    return dict(config=signature(cfg),lessons=records,
          coefficients={k:dict(width=len(w),proof=signature(w.tolist()),rms=float(np.sqrt((w*w).mean())))
                        for k,w in weights.items()})


def total(cfg,learning,rows):
    summary=exam.results(rows)
    reference=sum(max(10*x["direct"],10*x["granted"]-1) for x in rows if x["mode"]=="full")
    return dict(cfg=signature(cfg),fit=signature(learning),held=signature(rows),
              hindsight10=reference,**summary)


def proof(p,doc):
    return dict(input=digest(p/"fit.json"),source=digest(p/"result.json"),rows=doc["held"],
                parts=[digest(p/(v+str(i)+".json")) for v in task.PANELS for i in (0,1)])


@torch.inference_mode()
def run(h,a,i,k,restart):
    assert k=="open"
    start=time.monotonic()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cfg=config(h,a,i)
    p=folder(h,a,i)
    p.mkdir(exist_ok=True)
    lab.put(p/"settings.json",cfg,restart)
    actors,light,tiles,prior=before.models(h,a,i)
    world=actors["timely"],light,tiles,prior
    weights,lessons_used=lessons(h,a,i,world)
    learning=fit_record(cfg,weights,lessons_used)
    lab.put(p/"fit.json",learning,restart)
    print(a,i,"matched",len(lessons_used),round(time.monotonic()-start,2),flush=True)
    allrows=[]
    for v in task.PANELS:
        for d in (0,1):
            rows=transfer(h,a,i,v,d,world,weights)
            lab.put(p/(v+str(d)+".json"),rows,restart)
            allrows.extend(rows)
            print(a,i,v,d,round(time.monotonic()-start,2),flush=True)
    doc=total(cfg,learning,allrows)
    lab.put(p/"result.json",doc,restart)
    if restart:
        lab.put(p/"restart.json",proof(p,doc),False)
    print(a,i,doc["out"]["full"]["total"],restart,doc["advantage"],flush=True)


if __name__=="__main__":
    run(**lab.previous.args())
