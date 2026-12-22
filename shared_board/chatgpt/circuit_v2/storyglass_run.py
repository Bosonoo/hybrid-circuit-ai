"""STORYGLASS. Reopen the actual final state before permitting a new inspection."""
from pathlib import Path
import sys
import time
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import foreleaf_run as parent
import nearline_run as trained
import storyglass_cases as task
import storyglass_cell as cell
from foreleaf_run import digest,signature,read,ending,relay,N
from nearline_run import keep

LOCK="3366ca67d96e97244573cec090c6b74b789521ff2a42a6574f7091d23eebef05"
CODE=tuple(sorted(set((*parent.FILES,*trained.CODE,"storyglass_run","storyglass_cell",
                 "storyglass_cases","byheart_cell","marginaliar_release","inset_cell"))))
ACTORS=trained.frozen.WRITERS
ORDERS=tuple((p,d,q) for group in task.SPLIT for p in group for d in task.DRAWS for q in task.KINDS)


def home(h,a,i,k):
    return h/("v2storyglass"+k+a+str(i))


def model(a):
    return "grurich" if a=="bareequalres" else "rich"


def config(h,a,i,k,get=read):
    assert a in ACTORS and 1<=i<=3 and k in parent.COURSES and task.lock()==LOCK
    old=parent.folder(h,a,i,k)
    cfg=get(old/"settings.json")
    current=parent.design(h,a,i,k,get)
    assert cfg["software"].split("+")[0]==current["software"].split("+")[0]
    assert cfg==dict(current,software=cfg["software"])
    assert get(old/"restart.json")==parent.proof(old)
    control=trained.folder(h,i,model(a))
    result=get(control/"result.json")
    fit=get(control/"fit.json")
    assert get(control/"restart.json")==trained.verify(control,fit,result)
    desc=get(control/"settings.json")
    assert desc["lock"]==trained.LOCK
    assert len(fit["heads"]["joint"]["contact"])==32
    return dict(actor=a,seed=i,course=k,lock=LOCK,device="cpu",threads=1,
         writer=cfg["weights"],eye=cfg["paper"],papers=digest(old/"restart.json"),
         local=desc["model"],projection=digest(control/"fit.json"),forecast=cfg["contacts"],
         order=signature(ORDERS),prior=cfg["step"],limit=[64,12],charge=cell.LEVEL,
         ridge=cell.gain.RIDGE,cost=cell.gain.COST,rng=task.SEED+i,voltage=16,
         torch=str(torch.__version__),numpy=str(np.__version__),
         code={n:digest(Path(__file__).with_name(n+".py")) for n in CODE})


def pack(data):
    return np.stack([v["trace"] for v in data]),np.array([v["match"] for v in data])


def fit(rows,i):
    assert len(rows)==192 and all(not r["held"] for r in rows)
    y=np.array([v["answers"]["paper"]["hit"]-v["answers"]["none"]["hit"] for v in rows])
    return cell.adjust(*pack(rows),y,task.SEED+i)


def votes(data,w):
    return cell.choice(*pack(data),np.array([r["opposite"] for r in data]),w,
                       np.array([r["prior"] for r in data]))


def shot(p,order):
    panel,d,q=order
    return p/(panel+str(d)+"_"+q+".json")


def describe(order,seal,prev,fit_signal):
    return dict(config=seal,sequence=list(order),source=prev,teaching=fit_signal)


def session(h,a,i,k):
    cfg=read(parent.folder(h,a,i,k)/"settings.json")
    world=parent.load(h,a,i,k,cfg)
    probe=trained.frozen.old.restore(h,i,model(a)).requires_grad_(False)
    coeff=read(trained.folder(h,i,model(a))/"fit.json")["heads"]["joint"]["contact"]
    former=read(parent.access.folder(h,a,i)/"fit.json")["weights"]["early"]
    return world,probe,torch.tensor(coeff),former


def roots(h,a,i,k,panel,d):
    old=parent.folder(h,a,i,k)
    z=ending.folder(h,a,i,k)
    p=ending.original(h,a,i,k)
    path=parent.item(old,panel,d)
    rec=read(path)
    assert read(old/"result.json")["inputs"][2*parent.PANEL.index(panel)+d]==digest(path)
    _,prior=parent.verify(old,p,z,read(old/"settings.json"),panel,d)
    expected=read(z/(panel+".json"))["entries"][d]["states"][str(parent.LIMIT)]
    state=ending.read_state(ending.at(z,panel,d),expected)
    assert expected==prior["job"]["initial"]
    return state,read(p/(panel+".private")),prior


def examine(active,archive,panel,d,k,weights):
    (author,light,tiles),reader,head,old=active
    z,docs,earlier=archive
    start=parent.src.key(z)
    rails=relay.rc.alphabet()
    passages=parent.traces(author,rails,docs)
    display=parent.Display(light,tiles,d,[row[2] for row in passages])
    question=task.questions(panel)[k]
    x,stage=author.proposed(z[1],[question]*N)
    before=parent.fingerprint(stage[1])
    feature=cell.forecast(author,stage,x,rails,passages[d][0],passages[1-d][0],old)
    limit=64 if k in task.KINDS[:2] else 12
    granted=torch.ones(N,dtype=torch.bool)
    answers={}
    seals=[]
    def say(label,state):
        answer,after=parent.base.decode_batch(author,state,author.port.mask,None,limit,True)
        answers[label]=answer
        seals.append((label,parent.fingerprint(after)))
        assert before==parent.fingerprint(stage[1])
    def see(mode,view,mask):
        calls=[]
        def peek(j):
            calls.append(j)
            return display.read(view,j)
        ready,share=cell.observe(author,stage,mask,peek,reader,head,mode)
        assert calls==torch.nonzero(mask).flatten().tolist()
        assert not share[~mask].any()
        return ready,share
    # The learned branch is executed before collecting any examiner outcomes.
    if weights is not None:
        selected=votes(feature,weights)
        opening=torch.tensor([r["choose"]>0. for r in selected])
        attempted,_=see("joint","own",opening)
        say("choice",attempted)
    assert task.f.transfer(panel)==(weights is not None)
    say("none",author.admit(stage,~granted,None))
    for mode,view,key in (("joint","own","paper"),("joint","other","rival"),
                          ("joint","blank","blank"),("first","own","first")):
        startpoint,shares=see(mode,view,granted)
        say(key,startpoint)
        if key=="paper":
            for j,r in enumerate(feature):
                r.update(first=float(shares[j,0]),winning=int(shares[j].argmax()))
    say("old",author.admit(stage,granted,lambda j:display.read("own",j)))
    if k in ("object","job"):
        for name,source in (("none","direct"),("old","own")):
            assert answers[name]==earlier[k]["answers"][source]
    if weights is not None:
        assert len(selected)==N and all(answers["choice"][j]==answers["paper" if v else "none"][j]
                                       for j,v in enumerate(opening))
    assert start==parent.src.key(z)
    visible={view:[display.info[view,j] for j in range(N)] for view in ("own","other","blank")}
    examples=task.assess(docs,panel,d,k,feature,answers,visible)
    return dict(initial=start,pre=before,after=signature(seals),screens=signature(visible),
                trial=signature(examples),examples=examples)


def verify_part(path,info,get=read):
    entry=get(path)
    assert entry["info"]==info and entry["elapsed"]>0.
    result=entry["record"]
    assert result["trial"]==signature(result["examples"])
    panel,d,k=info["sequence"]
    for j,row in enumerate(result["examples"]):
        assert (row["panel"],row["draw"],row["kind"],row["j"])==(panel,d,k,j)
        assert row["held"]==int(task.f.transfer(panel))
        assert row["answers"]["blank"]==row["answers"]["none"]
    assert len(result["examples"])==N
    return result


def finish(p,rows,coefs):
    ds=votes(rows,coefs)
    assert len(rows)==384 and all(set(v)==set(task.RULES) for v in ds)
    return dict(setup=digest(p/"settings.json"),fit=digest(p/"fit.json"),
         papers=[digest(shot(p,order)) for order in ORDERS],
         table=signature(rows),decisions=signature(ds),**task.summary(rows,ds))


def proof(p):
    return dict(complete=digest(p/"result.json"),restored=len(ORDERS),rechecks=384)


@torch.inference_mode()
def run(h,a,i,k,stage):
    assert sys.flags.isolated and not sys.flags.optimize and stage in ("pilot","all","restart")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    root=home(h,a,i,k)
    root.mkdir(exist_ok=True)
    seal=keep(root/"settings.json",config(h,a,i,k))
    active=session(h,a,i,k)
    again=stage=="restart"
    data=[]
    w=None
    stamp=""
    prior=None
    for pos,order in enumerate(ORDERS):
        if pos==16:
            w=fit(data,i)
            stamp=keep(root/"fit.json",dict(fit=w,source=signature(data),seal=seal))
        p,d,q=order
        prev=digest(parent.item(parent.folder(h,a,i,k),p,d))
        info=describe(order,seal,prev,stamp)
        path=shot(root,order)
        if not path.is_file() or again:
            if again:
                assert path.is_file()
            if (p,d)!=prior:
                archive=roots(h,a,i,k,p,d)
                prior=p,d
            begin=time.perf_counter()
            obj=examine(active,archive,p,d,q,w)
            if again:
                assert obj==verify_part(path,info)
            else:
                keep(path,dict(info=info,record=obj,elapsed=time.perf_counter()-begin))
        data.extend(verify_part(path,info)["examples"])
        if pos%4==3:
            print(a,i,k,stage,p,d,len(data),flush=True)
            if stage=="pilot":
                return
    result=finish(root,data,w)
    if again:
        assert result==read(root/"result.json")
    keep(root/"result.json",result)
    if again:
        keep(root/"restart.json",proof(root))
    print(result["timing"],flush=True)


if __name__=="__main__":
    run(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]),sys.argv[4],sys.argv[5])
