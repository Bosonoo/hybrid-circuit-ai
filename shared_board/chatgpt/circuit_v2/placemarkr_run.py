"""PLACEMARKR. Rerun the actual reader with high agreement contacts."""
from pathlib import Path
import sys
import time
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import placemarkr_cell as cell
import placemark_run as first
from placemark_run import (exam,before,task,archive,source,lab,N,read,digest,PARENTS,signature,body,
       exact,LEARN,queries,prepare,problem,branch,record,fit_record,proof)

CODE=("placemarkr_cell","placemarkr_run",*first.CODE)


def folder(h,a,i):
    return h/("v2placemarkr"+a+str(i))


def seal():
    return signature([first.seal(),cell.LOW,cell.ROUTES])


def config(h,a,i,get=read):
    p=first.folder(h,a,i)
    cfg=first.config(h,a,i,get)
    assert get(p/"settings.json")==cfg
    assert get(p/"restart.json")==first.proof(p,get(p/"result.json"))
    return dict(cfg,parent=digest(p/"restart.json"),study=seal(),low=cell.LOW,
            code={name:digest(Path(__file__).with_name(name+".py")) for name in CODE})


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


def paired(rows):
    table={(x["panel"],x["j"],x["task"],x["draw"]):x for x in rows}
    assert len(table)==192
    groups=[(x,table[k[:3]+(1,)]) for k,x in table.items() if k[-1]==0]
    valid=[sorted(g,key=lambda x:x["utility"]) for g in groups
           if all(x["eligible"] for x in g) and sum(x["utility"]==1 for x in g)==1]
    return dict(both=len(valid),helpful=sum(b["look"]*(1-a["look"]) for a,b in valid),
                harmful=sum(a["look"]*(1-b["look"]) for a,b in valid),
                opposite=sum(a["utility"]<0 for a,b in valid))


def total(cfg,learning,rows,base):
    doc=first.total(cfg,learning,rows)
    plus=[x for x in rows if x["mode"]=="add"]
    doc["out"]["add"]=dict(total=exam.tally(plus),tasks={k:task.score(
            [x for x in plus if x["task"]==k]) for k in task.FIELDS})
    t=doc["out"]["full"]
    doc["gap"]["add"]=t["total"]["cost10"]-doc["out"]["add"]["total"]["cost10"]
    old=base["out"]["full"]
    for k in ("cue","early","fixed","never","always"):
        assert doc["out"][k]==base["out"][k]
    gap=t["total"]["cost10"]-old["total"]["cost10"]
    ok=all(t["tasks"][k]["spoiled"]<=old["tasks"][k]["spoiled"]+1 for k in ("name","item"))
    subset={m:paired([x for x in rows if x["mode"]==m]) for m in cell.ROUTES}
    doc.update(extra10=gap,subset=subset,kept=int(ok),revision=int(doc["advantage"] and gap>=40 and ok))
    return doc


def compare_rows(rows,base):
    selection=lambda x:(x["panel"],x["draw"],x["j"],x["task"],x["mode"])
    expected={selection(x):x for x in base}
    assert len(expected)==len(base)
    count=0
    for item in rows:
        if item["mode"]=="add":
            continue
        prior=expected[selection(item)]
        for k in ("first","final","peer_first","peer_final","question","eligible","direct","granted","blank","utility"):
            assert prior[k]==item[k],k
        if item["mode"] in ("cue","early","fixed","never","always"):
            assert item==prior
        count+=1
    assert count==len(base)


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
    parent=first.folder(h,a,i)
    reference=read(parent/"fit.json")
    assert learning["lessons"]==reference["lessons"]
    assert learning["coefficients"]["cue"]==reference["coefficients"]["cue"]
    allrows=[]
    for v in task.PANELS:
        for d in (0,1):
            rows=transfer(h,a,i,v,d,world,weights)
            compare_rows(rows,read(parent/(v+str(d)+".json")))
            lab.put(p/(v+str(d)+".json"),rows,restart)
            allrows.extend(rows)
            print(a,i,v,d,round(time.monotonic()-start,2),flush=True)
    doc=total(cfg,learning,allrows,read(parent/"result.json"))
    lab.put(p/"result.json",doc,restart)
    if restart:
        lab.put(p/"restart.json",proof(p,doc),False)
    print(a,i,doc["out"]["full"]["total"],restart,doc["advantage"],flush=True)


if __name__=="__main__":
    run(**lab.previous.args())
