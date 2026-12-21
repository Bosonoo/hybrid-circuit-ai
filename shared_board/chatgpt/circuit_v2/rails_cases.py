"""RAILS. Registered practice-only moments and held pointing layouts."""
from collections import defaultdict
from pathlib import Path
from random import Random
from hashlib import sha256
import sys
import json
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from rails_cell import BODIES,LEVELS,Bridge,Writer,size,advance,inputs,rails,TOLERANCE
from book_train import digest,signature,store
from ferry_cases import layout,options,task,group,take
from ferry_replay import decode
from ferry_run import place
from ferryr_run import place as revised
from keyway_world import atlas
from porthole_train import BATCH,WINDOW,examples

SALT=7611007
STAGE="plain"
PARENT="briefbase"
BATCHES=64
KNOWN=("normal","rotate","shift","twice","missing","cancel")
HELD=("fresh","other","swap","counter")
KEYS=("levels","letters","proposal","decision")
GROUPS=("prior","fresh","transfer")
PLANS=KNOWN+HELD


def read(p):
    return json.loads(p.read_bytes())


def targets():
    return [j for j in take(STAGE) if task(STAGE,j)["task"]==4]


def arrange(j,trial):
    old=layout(STAGE,j,trial if trial in KNOWN else "normal")
    if trial in KNOWN:
        return old
    r=Random(SALT+1297*group(STAGE,j))
    indices=list(range(5))
    r.shuffle(indices)
    if trial in ("other","counter"):
        indices=indices[2:]+indices[:2]
    case=dict(old["case"],scene=SALT+1297*group(STAGE,j))
    centers=tuple(87+155*q+r.randint(-9,9) for q in range(5))
    labels=tuple(old["caps"][k] for k in indices)
    assert min(centers)>=68 and max(centers)<=731
    assert min(b-a for a,b in zip(centers,centers[1:]))>=136
    return dict(old,case=case,centers=centers,caps=labels)


def donor(j):
    ids=[i for i in targets() if group(STAGE,i)==group(STAGE,j)]
    assert len(ids)>1
    return ids[(ids.index(j)+1)%len(ids)]


def lock():
    ids=targets()
    assert len(ids)==len(set(ids))==36 and set(map(donor,ids))==set(ids)
    snapshots=[]
    for j in ids:
        a,b=arrange(j,"fresh"),arrange(j,"other")
        assert all(x!=y for x,y in zip(a["caps"],b["caps"],strict=True))
        assert a["centers"]==b["centers"] and a["case"]==b["case"]
        assert a==arrange(j,"swap") and b==arrange(j,"counter")
        assert all(a["case"]["scene"]!=layout(STAGE,k,"normal")["case"]["scene"] for k in ids)
        snapshots.append([j,donor(j),[arrange(j,q) for q in PLANS]])
    return signature(snapshots)


def original(root,seed,level):
    file=(place if level==8 else revised)(root,PARENT,seed)
    setup=read(file/"settings.json")
    receipt=read(file/"result.json")
    assert setup["retain"]==level and receipt["config"]==signature(setup)
    p=file/(STAGE+".json")
    assert receipt["panels"][STAGE]==digest(p)
    doc=read(p)
    assert doc["config"]==signature(setup) and doc["actions"]==digest(p.with_suffix(".npz"))
    items={}
    for s in doc["rows"]:
        j,v=s["j"],s["view"]
        if j not in targets() or v not in KNOWN:
            continue
        r,q=s["lines"]
        assert decode(r)[:2]==(2,True) and r["read"] and not r["code"]
        assert decode(q)[:2]==(4,True) and q["read"] and q["hidden"]
        items[j,v]=s
    assert len(items)==36*len(KNOWN)
    for (j,v),s in items.items():
        u=items[j,"normal"]["lines"][-1]
        assert all(u[k]==s["lines"][-1][k] for k in KEYS)
    return items,digest(p)


def reference(root,seed):
    prior,p=original(root,seed,8)
    later,q=original(root,seed,24)
    for k in prior:
        u,v=prior[k]["lines"],later[k]["lines"]
        assert u[0]==v[0] and all(u[1][z]==v[1][z] for z in KEYS)
    return (prior,later),(p,q)


def calibrate(root,seed,actor):
    source=root/"v2portholeschool"
    file=source/"eyes.npz"
    assert digest(file)==read(source/"receipt.json")["array"]
    for k in ("gru","rc"):
        receipt=read(root/("v2porthole"+k+str(seed))/"fit.json")
        assert receipt["training"]==digest(file)
        for name in ("porthole_train","porthole_light","porthole_cell"):
            assert receipt["code"][name]==digest(Path(__file__).with_name(name+".py"))
    with np.load(file,allow_pickle=False) as z:
        xy=z["xy"]
    assert len(xy)==832 and actor.kind=="gru"
    rng=np.random.default_rng(87909+seed)
    sum_gate=np.zeros(16,np.float64)
    square=sum_gate.copy()
    n=0
    errs=[0.,0.]
    for _ in range(BATCHES):
        ix=rng.integers(0,len(xy),BATCH)
        v=np.zeros((BATCH,16),np.float32)
        for raw,_,_ in examples(rng,xy[ix]):
            x=raw.numpy()
            reset,_,_,_=inputs(actor.p,x,v)
            sum_gate+=reset.sum(0,dtype=np.float64)
            square+=np.square(reset.astype(np.float64)).sum(0)
            n+=BATCH
            a,b=advance(actor.p,"gru",x,v)
            c,d=rails(actor.p,x,v)
            errs[0]=max(errs[0],float(abs(b-d).max()))
            errs[1]=max(errs[1],float(abs(a-c).max()))
            v=b
    assert n==BATCHES*BATCH*WINDOW==32768
    mean=sum_gate/n
    return mean.astype(np.float32),dict(sensor=digest(file),events=n,mean=mean.tolist(),
        deviation=np.sqrt((square/n-mean*mean).clip(min=0.)).tolist(),state=errs[0],action=errs[1])


def setup(root,seed):
    sources={k:Writer(root,k,seed) for k in ("rc","gru")}
    assert np.array_equal(sources["rc"].w,sources["gru"].w)
    r,info=calibrate(root,seed,sources["gru"])
    palms={k:Bridge(sources["rc" if k=="rc" else "gru"],k,r) for k in BODIES}
    sizes={k:size(v.p) for k,v in palms.items()}
    assert list(sizes.values())==[1620,1635,1635,1075]
    bank,font=atlas(root)
    prior,(p,q)=reference(root,seed)
    cfg=dict(seed=seed,salt=SALT,panel=STAGE,deck=lock(),original=p,revision=q,
        rc=sources["rc"].proof["motor"],gru=sources["gru"].proof["motor"],
        font=font,sight=sources["rc"].proof["sight"],periods=BATCHES,
        counts=sizes,hold=list(LEVELS),calibration=info,tolerance=TOLERANCE,
        code={k:digest(Path(__file__).with_name(k+".py")) for k in
          ("rails_cell","rails_cases","rails_run","ferry_run","ferry_world","ferry_replay",
           "ferry_cases","ferry_cell","keyway_world","keyway_cell","postmark_mount",
           "porthole_cell","porthole_light","porthole_train")})
    return palms,bank,prior,cfg
