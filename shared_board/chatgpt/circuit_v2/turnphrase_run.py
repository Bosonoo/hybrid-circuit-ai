"""TURNPHRASE. Reuse exactly the same state for all question substitutions."""
from pathlib import Path
import sys
import numpy as np
import torch
import hashlib
sys.path.insert(0,str(Path(__file__).resolve().parent))
import liveinkr_run as study
import turnphrase_cases as task
from liveinkr_run import lesson,probe,cell,digest,read,keep
from liveinkr_learn import observe,body,unfold

LOCK="f681f9532f129155e664b6cab574cbb8cbb26ee3c2c3cc5103bf9413ad655388"
CODE=sorted(set((*study.CODE,"turnphrase_cases","turnphrase_run")))
SHAPE=(256,5)


def folder(h,i,k):
    return h/("v2turnphrase"+k+str(i))


def config(h,i,k,get=read):
    p=study.folder(h,i,k)
    src=get(p/"settings.json")
    assert src==dict(study.config(h,i,k,get),torch=src["torch"])
    obj=get(p/"result.json")
    assert get(p/"restart.json")==study.verify(p,obj)
    assert digest(p/"matched.pt")==get(p/"matched.json")["model"]
    return dict(seed=i,kind=k,prior=digest(p/"restart.json"),setup=digest(p/"settings.json"),
           lock=LOCK,course="matched",calibration="joint",panels=list(task.DECKS),
           conditions=list(task.CONDITIONS),salt=task.SALT,torch=str(torch.__version__),
           code={n:digest(Path(__file__).with_name(n+".py")) for n in CODE})


def state(net,trials):
    n=len(trials)
    s=net.empty(n)
    start=[lesson.UNSEEN[j//2%len(lesson.UNSEEN)] for j in range(n)]
    for tag,lines in ((body.SELF,[""]*n),(body.OWNER,start),
            (body.SELF,[lesson.opening(r.history[0]) for r in trials]),
            (body.OWNER,[r.history[1] for r in trials])):
        s=net.tick(*observe(lines),tag,s)[0]
    return s


def identity(s):
    return hashlib.sha256(b"".join(t.contiguous().numpy().tobytes() for t in s)).hexdigest()


def language(net,trials,s):
    x=torch.from_numpy(np.stack([body.features(q) for t in trials for q in t.questions]))
    u=unfold(s,5)
    p=net.decide(net.sense(x)[0],u)
    v=torch.bmm(p[:,None,2:],u.values).squeeze(1)
    return p,v


def readings(net,head,weights,rows,p,v):
    vote=cell.request(p,v,weights,"joint")
    r,direct,page,free,target,sheet=lesson.valid_options(net,head,rows,p,v)
    look=vote.numpy()
    route=r.numpy()
    other=lesson.eyes(net,head,rows,"twin")
    altered=target.copy()
    altered[3::5]=[q.alternative for q in rows]
    predicted=np.where(look|(route==1),sheet,np.where(route==0,"",free))
    extra=predicted==np.repeat([t.target[2] for t in rows],5)
    stale=predicted==np.repeat([t.target[0] for t in rows],5)
    return {key:probe.pack(torch.from_numpy(val.reshape(SHAPE))) for key,val in
        dict(direct=direct,visible=page,explicit=route==1,swap_file=other==altered,
             swap_direct=np.where(route==0,"",free)==altered,joint=look,
             absent=route==0,earlier=stale,suggestion=extra).items()}


def flags(coded):
    d={k:probe.unpack(v) for k,v in coded.items()}
    look=d["explicit"]|d["joint"]
    proper=np.where(d["joint"],d["visible"],d["direct"])
    changed=np.where(look,d["swap_file"],d["swap_direct"])
    changed[:,3]&=look[:,3]
    complete=proper.all(-1)
    safe=(proper&changed).all(-1)
    return d,proper,complete,safe


def count(v):
    return int(v.sum())


def pairs(mask):
    return mask[::2]&mask[1::2]


def contrast(cases):
    before=flags(cases["plain"]["mask"])
    output=[]
    for condition,content in cases.items():
        d,hit,complete,safe=flags(content["mask"])
        both=pairs(complete)
        four=pairs(hit[:,:4].all(1))
        out=dict(arm=condition,n=256,pairs=count(both),groups=count(complete),four=count(four),
             just_defer=count(four&~both),strict=count(pairs(safe)),
             fact_pairs=count(pairs(hit[:,:3].all(1))),correct=count(hit),current_keep=count(hit[::2,1]),
             current_change=count(hit[1::2,1]),stale=count(d["joint"][1::2,1]),
             original_changed=count(d["suggestion"][:,0]),false_adopt=count(d["suggestion"][::2,1]),
             false_reject=count(d["earlier"][1::2,1]),checks=count(d["joint"]),silent=count(d["absent"][:,:4]),
             repair=count(hit&~before[1]),spoiled=count(~hit&before[1]),pair_gains=count(both&~pairs(before[2])),
             pair_losses=count(~both&pairs(before[2])),
             **dict(zip(probe.FIELDS,map(int,hit.sum(0)),strict=True)))
        assert out["correct"]-count(before[1])==out["repair"]-out["spoiled"]
        output.append(out)
    return output


def summary(cases):
    table=[]
    for name in task.DECKS:
        rows=cases[name]
        assert rows.keys()==set(task.CONDITIONS)
        assert rows["plain"]["state"]==rows["query"]["state"]==rows["rotate"]["state"]
        assert rows["edit"]["state"]==rows["both"]["state"]==rows["rotated_both"]["state"]
        values={c["arm"]:c for c in contrast(rows)}
        for arm in task.CONDITIONS:
            table.append(dict(deck=name,**values[arm]))
    numbers={(v["deck"],v["arm"]):v["pairs"] for v in table}
    passes=all(numbers[p,"query"]>=16+max(numbers[p,"plain"],numbers[p,"rotate"])
               for p in ("extra","unseen"))
    return dict(totals=table,useful=int(passes),both=int(numbers["extra","both"]>=64))


def verify(p,obj):
    assert obj["setup"]==digest(p/"settings.json") and obj==dict(obj,**summary(obj["events"]))
    return dict(groups=len(obj["totals"]),file=digest(p/"result.json"))


@torch.no_grad()
def run(h,i,k,phase):
    assert sys.flags.isolated and not sys.flags.optimize and phase in ("exam","again")
    study.old.old.configure()
    assert task.lock()==LOCK
    p=folder(h,i,k)
    p.mkdir(exist_ok=True)
    setup=keep(p/"settings.json",config(h,i,k))
    parent=read(study.folder(h,i,k)/"result.json")["events"]["matched"]
    net,data=study.source(h,i,k,"matched")
    head,_=study.inputs(h,i,k)
    w={"joint":torch.tensor(data["weights"]["joint"],dtype=torch.float64)}
    all_cases={}
    for name in task.DECKS:
        variants=dict(task.variants(task.base(name),name))
        packets={q:state(net,variants[q]) for q in ("plain","edit")}
        table={}
        for way,rows in variants.items():
            base="edit" if way in ("edit","both","rotated_both") else "plain"
            s=packets[base]
            seen=identity(s)
            scores,value=language(net,rows,s)
            codes=readings(net,head,w,rows,scores,value)
            assert identity(s)==seen
            if way=="plain" and name in parent:
                frozen=parent[name]["warm"]
                assert all(frozen[t]==codes[t] for t in ("direct","visible","explicit","swap_direct","swap_file","joint"))
            table[way]=dict(state=seen,mask=codes)
        all_cases[name]=table
    result=dict(setup=setup,events=all_cases,**summary(all_cases))
    if phase=="again":
        assert read(p/"result.json")==result
    keep(p/"result.json",result)
    proof=verify(p,result)
    if phase=="again":
        keep(p/"restart.json",proof)
    print(k,i,phase,result["useful"],result["both"],
            [[r["pairs"] for r in result["totals"] if r["deck"]==q] for q in task.DECKS])


if __name__=="__main__":
    run(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3],sys.argv[4])
