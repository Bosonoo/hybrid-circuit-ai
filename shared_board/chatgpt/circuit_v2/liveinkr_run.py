"""LIVEINKR. Practice, verify, restore, and compare filters on matched events."""
from pathlib import Path
import sys
import time
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import liveinkr_learn as lesson
from liveinkr_learn import ARMS,task,old,cell,probe,spell
from pagecall_run import keep,read,digest
import nearline_run as eye

LOCK="855d00ef0dc34e071f988cfac8317d25cf60a207d17d998b0b724d630e2182a2"
CODE=sorted(set((*old.CODE,*eye.CODE,"liveinkr_learn","liveinkr_run")))
RULES=("old","joint","blind","sham","original","always","weak")
STATES=("clean","warm","erased")


def folder(h,i,k):
    assert i in (1,2,3) and k in task.ACTORS
    return h/("v2liveinkr"+k+str(i))


def config(h,i,k,load=read):
    p=old.folder(h,i,k)
    t=eye.folder(h,i,k)
    prior=load(p/"settings.json")
    assert prior==dict(old.configuration(h,i,k,load),package=prior["package"])
    assert load(p/"restart.json")==old.receipt(p,load(p/"result.json"))
    c=load(t/"settings.json")
    assert c==dict(eye.config(h,i,k,load),torch=c["torch"])
    assert prior["model"]==c["model"]
    assert load(t/"restart.json")==eye.verify(t,load(t/"fit.json"),load(t/"result.json"))
    return dict(seed=i,kind=k,lock=LOCK,prior=prior["model"],control=digest(p/"contact.json"),
         display=digest(t/"fit.json"),arms=list(ARMS),rules=list(RULES),states=list(STATES),
         panels=list(task.PANELS),window=3,cap=64,rate=lesson.RATE,steps=lesson.STEPS,
         batch=lesson.BATCH,salt=lesson.SALT,clip=1.,cost=cell.PENALTY,ridge=cell.RIDGE,
         files={k:digest(Path(__file__).with_name(k+".py")) for k in CODE},
         torch=str(torch.__version__),numpy=str(np.__version__))


def inputs(h,i,k):
    j=read(old.folder(h,i,k)/"contact.json")
    w=torch.tensor(j["weights"]["joint"],dtype=torch.float64)
    x=read(eye.folder(h,i,k)/"fit.json")["heads"]["joint"]["contact"]
    head=torch.tensor(x)
    assert head.shape==(32,) and w.shape==(21,)
    return head,w


def source(h,i,k,arm):
    p=folder(h,i,k)
    net=old.restore(h,i,k)
    fit=read(p/(arm+".json"))
    assert digest(p/"settings.json")==fit["config"] and fit["arm"]==arm
    if arm!="frozen":
        path=p/(arm+".pt")
        assert digest(path)==fit["model"]
        net.load_state_dict(torch.load(path,weights_only=True,map_location="cpu"),strict=True)
    return net.eval().requires_grad_(False),fit


def fit(h,i,k,arm,head):
    p=folder(h,i,k)
    net=old.restore(h,i,k)
    start=time.perf_counter()
    net,trace=lesson.learn(net,i,arm)
    elapsed=time.perf_counter()-start
    model=read(p/"settings.json")["prior"]
    if arm!="frozen":
        path=p/(arm+".pt")
        if not path.exists():
            with path.with_suffix(".tmp").open("xb") as out:
                torch.save(net.state_dict(),out)
            path.with_suffix(".tmp").rename(path)
        saved=torch.load(path,map_location="cpu",weights_only=True)
        assert all(torch.equal(v,saved[n]) for n,v in net.state_dict().items())
        model=digest(path)
    with torch.no_grad():
        weights,info=lesson.calibrate(net,head,i)
    keep(p/(arm+".json"),dict(config=digest(p/"settings.json"),arm=arm,
        eligible=info,weights={m:v.tolist() for m,v in weights.items()},model=model,
        seconds=elapsed,history=trace,size=old.old.numbers(net)))


def record(net,head,rows,weights,original,state):
    p,v=lesson.before(net,rows,state!="clean",state=="erased")
    votes={m:cell.request(p,v,weights if m!="old" else {"joint":original},
                         m if m!="old" else "joint") for m in RULES}
    # Sealed choices first. Now compare the same proposal with the available
    # file and the opposite file. No role or correctness label has been passed.
    r,base,offered,free,desired,paper=lesson.valid_options(net,head,rows,p,v)
    r=r.numpy()
    twin=lesson.eyes(net,head,rows,"twin")
    targets=desired.copy()
    targets[3::5]=[q.alternative for q in rows]
    flags=dict(direct=base,visible=offered,explicit=r==1,
        swap_direct=np.where(r==0,"",free)==targets,swap_file=twin==targets)
    assert np.array_equal(r==2,votes["always"].numpy())
    for k,x in votes.items():
        flags[k]=x.numpy()
    return {k:probe.pack(torch.from_numpy(x.reshape(-1,5))) for k,x in flags.items()}


def metrics(arm,panel,state,cases):
    raw={k:probe.unpack(v) for k,v in cases.items()}
    direct,view=raw["direct"],raw["visible"]
    out=[]
    for key in RULES:
        extra=raw[key]
        chosen=raw["explicit"] | extra
        hit=np.where(extra,view,direct)
        swap=np.where(chosen,raw["swap_file"],raw["swap_direct"])
        swap[:,3]&=chosen[:,3]
        assert not (extra & raw["explicit"]).any()
        complete=hit.all(-1)
        safe=complete&swap.all(-1)
        helped=hit & ~direct
        hurt=direct & ~hit
        def c(x):
            return int(x.sum())
        def pairs(x):
            return c(x.reshape(-1,2).all(1))
        row=dict(arm=arm,panel=panel,state=state,rule=key,n=len(hit),
              opening=c(hit[:,0]),current=c(hit[:,1]),mention=c(hit[:,2]),
              paper=c(hit[:,3]),defer=c(hit[:,4]),groups=c(complete),pairs=pairs(complete),
              exchange=c(safe),strict=pairs(safe),protected=c(swap[:,0]),
              new_name=c(hit[1::2,1]),stay=c(hit[::2,1]),stale=c(extra[1::2,1]),
              wrong_after_change=c(extra[1::2,1]&~hit[1::2,1]),explicit=c(raw["explicit"]),
              extra=c(extra),waste=c(extra&direct),repair=c(helped),spoil=c(hurt),
              net=c(helped)-c(hurt),opening_checks=c(extra[:,0]),
              opening_repair=c(helped[:,0]),opening_spoil=c(hurt[:,0]),
              direct_opening=c(direct[:,0]),unchanged=c(complete&direct.all(-1)))
        out.append(row)
    return out


def scores(events):
    results=[]
    for a in ARMS:
        for name in task.PANELS:
            for state in STATES:
                results.extend(metrics(a,name,state,events[a][name][state]))
    data={(r["arm"],r["panel"],r["state"],r["rule"]):r for r in results}
    old=data["frozen","values","clean","old"]["pairs"]
    retained=data["matched","values","clean","joint"]["pairs"]
    short=data["short","values","warm","joint"]["pairs"]
    trained=data["matched","values","warm","joint"]["pairs"]
    extra=data["matched","extra","warm","joint"]["pairs"]
    gate=trained>=103 and retained>=old-2 and trained-short>=13 and extra>=64
    return dict(totals=results,decision=dict(old=old,retained=retained,short=short,
                    trained=trained,extra=extra,component=int(gate)))


@torch.no_grad()
def evaluate(h,i,k,head,w):
    events={}
    hashes={}
    p=folder(h,i,k)
    parent=old.restore(h,i,k)
    for arm in ARMS:
        net,trained=source(h,i,k,arm)
        hashes[arm]=digest(p/(arm+".json"))
        weights,info=lesson.calibrate(net,head,i)
        assert all(v.tolist()==trained["weights"][n] for n,v in weights.items())
        assert info==trained["eligible"]
        assert all(torch.equal(x,y) for x,y in zip(net.local.parameters(),parent.local.parameters(),strict=True))
        result={}
        for name in task.PANELS:
            rows=task.held(name)
            assert len(rows)==256
            result[name]={s:record(net,head,rows,weights,w,s) for s in STATES}
            assert result[name]["warm"]["blind"]==result[name]["erased"]["blind"]
        events[arm]=result
    return dict(config=digest(p/"settings.json"),models=hashes,events=events,**scores(events))


def verify(p,obj):
    assert obj["config"]==digest(p/"settings.json")
    assert obj["models"]=={a:digest(p/(a+".json")) for a in ARMS}
    assert obj==dict(obj,**scores(obj["events"]))
    return dict(result=digest(p/"result.json"),count=len(obj["totals"]))


def run(h,i,k,step):
    assert sys.flags.isolated and not sys.flags.optimize and step in ("fit","repeat")
    old.old.configure()
    assert lesson.lock()==LOCK
    p=folder(h,i,k)
    p.mkdir(exist_ok=True)
    keep(p/"settings.json",config(h,i,k))
    head,w=inputs(h,i,k)
    if step=="fit":
        for arm in ARMS:
            if not (p/(arm+".json")).is_file():
                fit(h,i,k,arm,head)
                print(k,i,arm,"ready")
    obj=evaluate(h,i,k,head,w)
    if step=="repeat":
        assert read(p/"result.json")==obj
    keep(p/"result.json",obj)
    proof=verify(p,obj)
    if step=="repeat":
        keep(p/"restart.json",proof)
    print(k,i,step,obj["decision"])


if __name__=="__main__":
    run(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3],sys.argv[4])
