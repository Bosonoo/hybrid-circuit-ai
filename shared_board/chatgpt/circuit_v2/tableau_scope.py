"""Privileged probes of a failed transfer, with neither new practice nor hand credit."""
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from parcel_world import answers,optical,Q,OBJECTS,TRANSFER,KEPT
from tableau_world import groups,stamp,cast,prompt,slots
from tableau_train import load_actor,datasets,slug,save
from tableau_run import mark


def word_directions(core):
    asks=torch.from_numpy(np.stack([optical(q.format(o=o,p=o)) for o in OBJECTS
                                    for qlist in Q for q in qlist]))
    keys=core.listen(asks[:,None])[0][:,0,128:].reshape(8,6,8)
    return F.normalize(keys.mean(1),dim=-1),keys


def similarity(eye,pattern,word,queries):
    images=torch.from_numpy(pattern[:-1])
    # Patches do not interact until write.
    latent=eye.key(F.silu(eye.field(images)))
    view=F.normalize(F.softplus(latent[:,:8]),dim=-1).reshape(8,36,8)
    paths=view@word.T
    result=[]
    for i,obj in enumerate(OBJECTS):
        for j,other in enumerate(OBJECTS):
            result.append(dict(icon=obj,word=other,mean=float(paths[i,:,j].mean()),
                first=int((paths[i].argmax(-1)==j).sum()),word_cos=float(word[i]@word[j]),
                min_question=float((queries[i]@word[j]).min()),
                max_question=float((queries[i]@word[j]).max())))
    return result


def histories(art):
    people=[]
    words=[]
    current=[]
    questions=[]
    objects=[]
    for d in groups():
        u=[cast(d,"original",k) for k in range(5)]
        a,b,c=[OBJECTS[j] for j in d["shapes"]]
        prefix=[TRANSFER[0].format(a=u[0],b=u[1],o=a),TRANSFER[0].format(a=u[2],b=u[3],o=b),
                KEPT[0].format(c=u[4],p=c)]
        names=answers(u)
        start=np.array([[0,-1,1,-1,2],[-1,0,-1,1,2]])
        ids=np.array(d["shapes"])*36+np.array(d["skins"])
        screen=np.where(start<0,288,ids[start])
        # Same order of stations as on screen.
        order=np.argsort(slots(d["order"],"original"))
        for role in range(5):
            people.append(names[order])
            words.append([optical(v) for v in prefix+[prompt(d,role)]])
            current.append(art[screen[:,order]])
            questions.append(optical(prompt(d,role)))
            objects.append(np.array(d["shapes"])[start[:,order]])
    return [torch.from_numpy(np.stack(v)) for v in (people,words,current,questions,objects)]


def guided(model,views,people,line,labels):
    # Only the object subaddress is altered. White patches are still masked.
    calls=iter(labels.unbind(1))
    def project(_m,_x,v):
        u=next(calls)
        return torch.cat([u+torch.log(-torch.expm1(-u.clamp_min(1e-30))),v[:,:,8:]],-1)
    handle=model.eye.key.register_forward_hook(project)
    try:
        y=model(views,people,line)
    finally:
        handle.remove()
    assert next(calls,None) is None
    return y


def summary(data):
    for condition in ("familiar","transfer"):
        for source in ("written","learned","meaning","wrong"):
            rows=[r for r in data if r["condition"]==condition and r["source"]==source]
            assert len(rows)==60 and len({(r["group"],r["role"]) for r in rows})==60
            good=[r["pred"]==r["role"] for r in rows]
            yield dict(condition=condition,source=source,good=sum(good),invented=sum(r["pred"]<0 for r in rows),
                       full=sum(all(good[i:i+5]) for i in range(0,60,5)),
                       giver=sum(good[0::5])+sum(good[2::5]),recipient=sum(good[1::5])+sum(good[3::5]),
                       keeper=sum(good[4::5]))


@torch.inference_mode()
def diagnose(root,family,seed):
    model,fit=load_actor(root,family,seed,True)
    tag=slug(family,True,seed)
    direction,q=word_directions(model.core)
    art,_,_=datasets()
    near=similarity(model.eye,art,direction,q)
    people,words,views,line,items=histories(art)
    before=model.core.start(len(words))
    results=dict(written=model.core.advance(words,before)[1],learned=model(views,people,line),
                 meaning=guided(model,views,people,line,direction[items]),
                 wrong=guided(model,views,people,line,direction[(items+1)%8]))
    assert torch.equal(results["learned"],model(views,people,line))
    records=[]
    for source,y in results.items():
        guess=y.argmax(-1).reshape(-1,5,3).numpy()
        for d,p in zip(groups(),guess,strict=True):
            truth=answers([cast(d,"original",k) for k in range(5)])
            for role,z in enumerate(p):
                matches=np.flatnonzero(np.all(truth==z,axis=1))
                pred=int(matches[0]) if len(matches) else -1
                records.append(dict(condition=d["condition"],source=source,group=d["group"],
                     role=role,shape=OBJECTS[d["shapes"][role//2]],pred=pred))
    doc=dict(fit=fit["sha256"],arm=tag,seed=seed,form=family,world=fit["worlds"],
             code=mark(Path(__file__).read_bytes()),receipt=mark(results["written"].numpy().tobytes()),
             details=records,pairs=near,panels=list(summary(records)))
    path=root/("v2tableauscope"+tag)
    path.mkdir(exist_ok=True)
    save(path/"audit.json",doc)
    print(tag,[(r["source"],r["good"],r["invented"]) for r in doc["panels"]],flush=True)


def emit():
    tables=defaultdict(list)
    for i in (1,2,3):
        for f in ("PD4","GP4"):
            arm=slug(f,True,i)
            path=Path("v2tableauscope"+arm)/"audit.json"
            if not (report.DATA/path).exists():
                continue
            a=report.read(path)
            folder=Path("v2tableau"+arm)
            assert a["fit"]==report.read(folder/"fit.json")["sha256"]
            assert a["code"]==mark(Path(__file__).read_bytes()) and a["world"]==stamp(list(groups()))
            assert a["panels"]==list(summary(a["details"])) and len(a["pairs"])==64
            if (report.DATA/folder/"scores.json").exists():
                old=report.read(folder/"scores.json")["earlier"]
                assert a["receipt"]==old["proposals"]
                assert sum(r["good"] for r in a["panels"] if r["source"]=="written")==old["correct"]
            for k in ("details","pairs","panels"):
                tables[k].extend(dict(arm=arm,**r) for r in a[k])
            tables["checks"].append({k:v for k,v in a.items() if k not in ("details","pairs","panels")})
    for k,rows in tables.items():
        report.output("tableau_scope_"+k+".csv",rows)
    print("TABLEAUSCOPE",len(tables["checks"]),"probes")


if __name__=="__main__":
    if len(sys.argv)>1:
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        diagnose(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]))
    else:
        emit()
