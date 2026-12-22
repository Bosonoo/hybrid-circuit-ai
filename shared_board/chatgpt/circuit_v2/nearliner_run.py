"""NEARLINER. Train only an electrical contact on displayed words and audit old and new reads."""
from pathlib import Path
import time
import sys
import hashlib
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import folioedge_run as frozen
import nearliner_cases as task
import nearliner_cell as cell
from folioedge_run import observe,body,read,digest,keep

import nearline_run as base
LOCK="3c085944b788104e4d858a8fcba5119f399154e8fc7bcf29cae37692bfd943d5"
CODE=(*base.CODE,"nearliner_cases","nearliner_cell","nearliner_run")


def folder(h,i,k):
    return h/("v2nearliner"+k+str(i))


def config(h,i,k,load=read):
    p=frozen.folder(h,i,k)
    assert task.lock()==LOCK
    assert load(p/"restart.json")==dict(result=digest(p/"result.json"),rows=96)
    c=load(p/"settings.json")
    assert c["lock"]==frozen.LOCK
    prior=base.folder(h,i,k)
    assert load(prior/"restart.json")==base.verify(prior,load(prior/"fit.json"),load(prior/"result.json"))
    return dict(earlier=digest(prior/"restart.json"),seed=i,kind=k,model=c["weights"],parent=digest(p/"restart.json"),lock=LOCK,
             updates=task.UPDATES,pool=task.SIZE,batch=task.BATCH,sample=task.SALT+59*i,
             learn=task.RATE,norm=task.CLIP,arms=list(cell.ARMS),
             torch=str(torch.__version__),numpy=str(np.__version__),
             code={n:digest(Path(__file__).with_name(n+".py")) for n in CODE})


from nearline_run import labels,random_order,mask,check


def held(features,keep,values,target,w,name):
    pred=cell.select(features,keep,w,name)
    answer=torch.bmm(pred[:,None],values).squeeze(1)
    return (answer-target).square().mean()


def fit(net,i):
    start=time.perf_counter()
    deck=task.practice(i)
    x,y=observe([s for s,_ in deck])
    z,mask=cell.field(net,x)
    z=z.detach()
    wanted=labels(deck)
    order,other=random_order(i)
    sessions={}
    for name in cell.FIT:
        t=time.perf_counter()
        f=cell.part(z,name).contiguous()
        target=wanted[other] if name=="shuffle" else wanted
        w=torch.nn.Parameter(torch.zeros(f.shape[-1]))
        opt=torch.optim.Adam([w],lr=task.RATE)
        curve=[]
        for u,j in enumerate(order,1):
            opt.zero_grad(set_to_none=True)
            loss=held(f[j],mask[j],y[j],target[j],w,name)
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_([w],task.CLIP,error_if_nonfinite=True)
            opt.step()
            if u==1 or u%50==0:
                curve.append(dict(update=u,mse=float(loss.detach()),grad=float(norm),norm=float(w.detach().norm())))
        assert torch.isfinite(w).all() and w.numel()==(16 if name=="shape" else 32)
        sessions[name]=dict(contact=w.detach().tolist(),curve=curve,seconds=time.perf_counter()-t)
    return dict(heads=sessions,seconds=time.perf_counter()-start,exposure=int(mask[order].sum()),
          pages=len(deck),samples=order.numel(),shuffle_matches=int(wanted.eq(wanted[other]).all(1).sum()))


def evaluate(net,items,fits,key,position=0,seen=None,paired=True):
    x,y=observe([s for s,t in items])
    gold=labels(items)
    pos=x[:,:,-1]
    result=[]
    for name in cell.ARMS:
        z=fits.get(name)
        weights=cell.project(net,x,name,z)
        value=cell.display(net,x,y,name,z)
        assert torch.isfinite(value).all() and not (weights*(1-pos)).any()
        good=check(value,gold)
        if seen is not None:
            good=good&seen
        out=good.reshape(-1,2).all(1).sum() if paired else -1
        top=weights.argmax(1)
        result.append(dict(deck=key,method=name,n=len(items),pair_test=int(paired),pos=position,
             correct=int(good.sum()),couples=int(out),top=int((top==position).sum()),
             attention=float(weights[:,position].mean()),hits=mask(good),
             trace=hashlib.sha256(weights.contiguous().numpy().tobytes()).hexdigest()))
    return result


@torch.inference_mode()
def exam(h,i,k,net,fit,again):
    heads={name:torch.tensor(t["contact"]) for name,t in fit["heads"].items()}
    old=frozen.old.old.directory(h,i,k)
    original=read(old/"result.json")
    front=read(frozen.folder(h,i,k)/"result.json")
    ref={(r["frame"],r["comma"],r["longer"],r["competitor"],r["displaced"],r["cap"]):r
         for r in front["rows"]}
    results=[]
    def ordered(s):
        return reversed(s) if again else s
    for panel in ordered(task.first.PANELS):
        key="first"+"".join(map(str,panel))
        rows=evaluate(net,task.opening(panel),heads,key,2*panel[-1])
        for r,cap in zip(rows[:3],(16,1,3),strict=True):
            assert r["correct"]==ref[(*panel,cap)]["correct"]
            earlier=np.unpackbits(np.frombuffer(bytes.fromhex(ref[(*panel,cap)]["flags"]),np.uint8))
            assert r["hits"]==np.packbits(earlier.reshape(-1,6)[:,0]).tobytes().hex()
        results.extend(rows)
    for p in ordered(task.TEST):
        results.extend(evaluate(net,task.new(p),heads,"fresh"+str(p),p))
    for name in ordered(task.old.PANELS):
        trials=task.old.held(name)
        earlier=original["results"][name]
        seen=torch.tensor([bool(t["visible_look"]) for t in earlier])
        rows=evaluate(net,[(t.shown,t.target[3]) for t in trials],heads,"prior_"+name,0,seen,False)
        assert rows[0]["hits"]==mask(torch.tensor([e["visible"] for e in earlier]))
        results.extend(rows)
    book={(r["method"],r["deck"]):r for r in results}
    for t in read(base.folder(h,i,k)/"result.json")["rows"]:
        if t["method"] not in (*cell.BASE,"joint"):
            continue
        rebuilt=book[("plain" if t["method"]=="joint" else t["method"],t["deck"])]
        assert t==dict(rebuilt,method=t["method"])
    for site in ordered((*task.FRESH,*task.STRESS)):
        results.extend(evaluate(net,task.trial(site),heads,
                 ("blind" if site in task.FRESH else "stress")+str(site),
                 site if site in task.FRESH else 3))
    x,y=observe([""])
    assert all(cell.display(net,x,y,q,heads.get(q)).abs().sum()==0 for q in cell.ARMS)
    return sorted(results,key=lambda q:(q["deck"],q["method"]))


def decide(rows):
    out=[]
    dev=[r for r in rows if not r["deck"].startswith(("blind","stress"))]
    earlier={r["method"]:r for r in summarize_development(dev)}
    fresh=[r for r in rows if r["deck"].startswith("blind")]
    hits={a:sum(r["correct"] for r in fresh if r["method"]==a) for a in cell.ARMS}
    n=sum(r["n"] for r in fresh if r["method"]=="plain")
    assert n==len(task.FRESH)*2*task.PAIRS
    for arm in cell.ARMS:
        ref=earlier[arm]
        pairs=min(r["couples"] for r in fresh if r["method"]==arm)
        advantage=hits[arm]-max(hits["plain"],hits["reverse"])
        ok=ref["component"] and 5*pairs>=4*task.PAIRS and 10*hits[arm]>=9*n and 20*advantage>=n
        out.append(dict(**ref,blind=hits[arm],blind_n=n,weakest=pairs,edge=advantage,
                        gain_shape=hits[arm]-hits["shape"],qualified=int(ok and arm=="relay")))
    return out


def summarize_development(rows):
    out=[]
    book={(r["method"],r["deck"]):r for r in rows}
    for arm in cell.ARMS:
        subset=[r for r in rows if r["method"]==arm]
        whole=[r for r in subset if r["pair_test"]]
        pos=[r for r in whole if r["deck"].startswith("first") and r["pos"]==0]
        moved=[r for r in whole if r["deck"].startswith("first") and r["pos"]>0]
        new=[r for r in whole if r["deck"].startswith("fresh")]
        prior=[r for r in subset if r["deck"].startswith("prior_")]
        assert len(pos)==len(moved)==16 and len(new)==len(task.TEST)
        bottom=min(t["correct"] for t in pos)
        displaced=min(t["correct"] for t in moved)
        pairs=min(t["couples"] for t in new)
        focus=sum(t["correct"] for t in new)
        fresh=sum(t["n"] for t in new)
        drop=max(book["old",t["deck"]]["correct"]-t["correct"] for t in prior)
        total=sum(t["correct"] for t in whole)
        n=sum(t["n"] for t in whole)
        margins=[total-sum(book[k,r["deck"]]["correct"] for r in whole) for k in ("old","shuffle")]
        ok=bottom*10>=18*task.PAIRS and displaced*10>=17*task.PAIRS and 10*focus>=9*fresh
        ok=ok and 5*pairs>=4*task.PAIRS and 5*min(margins)>=n and 100*drop<=2*lenheld(prior)
        out.append(dict(method=arm,first=bottom,moved=displaced,min_exchange=pairs,fresh=focus,
                    fresh_n=fresh,prior_drop=drop,correct=total,n=n,prior_gain=margins[0],
                    shuffled_gain=margins[1],component=int(ok)))
    return out


def lenheld(old):
    assert len(set(r["n"] for r in old))==1
    return old[0]["n"]


def verify(p,fit,obj):
    assert fit["source"]==digest(p/"settings.json")
    assert obj["seal"]==digest(p/"fit.json") and obj["summary"]==decide(obj["rows"])
    return dict(records=len(obj["rows"]),result=digest(p/"result.json"))


def run(h,i,k,step):
    assert sys.flags.isolated and not sys.flags.optimize and step in ("fit","repeat")
    frozen.old.old.configure()
    p=folder(h,i,k)
    p.mkdir(exist_ok=True)
    seal=keep(p/"settings.json",config(h,i,k))
    net=frozen.old.restore(h,i,k).requires_grad_(False)
    original={n:v.clone() for n,v in net.state_dict().items()}
    again=step=="repeat"
    if not again and not (p/"fit.json").is_file():
        keep(p/"fit.json",dict(source=seal,**fit(net,i)))
    trained=read(p/"fit.json")
    assert trained["source"]==seal and len(trained["heads"])==len(cell.FIT)
    rows=exam(h,i,k,net,trained,again)
    assert all(torch.equal(original[n],v) for n,v in net.state_dict().items())
    obj=dict(rows=rows,seal=digest(p/"fit.json"),summary=decide(rows))
    if again:
        assert obj==read(p/"result.json")
    keep(p/"result.json",obj)
    checked=verify(p,trained,obj)
    if again:
        keep(p/"restart.json",checked)
    print(k,i,step,[(x["method"],x["first"],x["moved"],x["fresh"],x["component"]) for x in obj["summary"]])


if __name__=="__main__":
    run(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3],sys.argv[4])
