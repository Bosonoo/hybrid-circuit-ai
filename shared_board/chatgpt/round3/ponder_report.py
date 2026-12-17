"""R3PONDER. Grade the public traces without any fitted weights."""
from pathlib import Path
import sys
import itertools
import numpy as np
import torch
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from ponder_exam import (CODE,TEST,DECKS,SALTS,BODIES,ARMS,TICKS,EVENTS,OUT,
                         ABC,SCALE,load,make)
from ponder_cell import WAIT,ASK,REPORT,DECLINE,replay,COST
from ponder_fit import UPDATES,BATCH,FIT
from canvas_report import write


def unpack(s,d):
    z=torch.tensor([ABC.index(a) for a in s],dtype=torch.long)
    return z.view(TEST,len(EVENTS),TICKS,*d)


def scaled(x):
    return torch.tensor(x,dtype=torch.float64)/SCALE


def judge(w,physical,response):
    rewards,good,point,named,ink=replay(physical,w)
    steps=unpack(response["action"],())
    assert steps.min()>=0 and steps.max()<=3
    idx=torch.arange(TEST)[:,None]
    phase=torch.arange(len(EVENTS))[None]
    time=torch.arange(TICKS)[None,None]
    done=steps.ne(WAIT)
    first=done.long().argmax(-1)
    t=torch.where(done.any(-1),first,TICKS-1)
    action=steps[idx,phase,t]
    exact=good[idx,phase,t].eq(1.)
    active=(action==REPORT)&exact
    any_motion=action==REPORT
    true=torch.full_like(action,REPORT)
    true[:,0]=ASK
    true[:,-1]=DECLINE
    intent=action.eq(true)
    correct=intent&(~any_motion|active)
    both=correct[:,1:3].all(1)
    changed=correct[:,3:5].all(1)
    full=correct.all(1)
    targeted=slice(1,6)
    mistake=(any_motion&~exact)
    earliest=good.eq(1.).long().argmax(-1)
    slack=(t[:,targeted]-earliest[:,targeted]).clamp_min(0)
    # Only give credit for promptness when the decision succeeds.
    slack=torch.where(correct[:,targeted],slack,TICKS)
    value=rewards[idx,phase,t,action].double()
    value=torch.where(action==WAIT,-1.,value)-COST*t
    q=dict(ask=correct[:,0],both=both,redirect=changed,
           continued=correct[:,:5].all(1),direct=correct[:,5],absent=correct[:,6],
           complete=full,individual=correct.double().mean(1),
           wrong=mistake.double().mean(1),timeout=(~done.any(-1)).double().mean(1),
           overask=(action[:,1:]==ASK).double().mean(1),
           fake=(action[:,0]==REPORT)|(action[:,6]==REPORT),
           delay=t.double().mean(1),excess=slack.double().mean(1),
           ask_time=t[:,0].double(),void_time=t[:,6].double(),priced=value.mean(1),
           start_wait=(steps[:,:,0]==WAIT).double().mean(1),
           physical=good[:,1:6,-1].eq(1.).all(1),
           names=named[:,1:6,-1].all(1),ink=ink[:,1:6,-1].all(1),
           pointing=point[:,1:6,-1].all(1),
           native_refusal=physical[:,[0,6],-1,0].eq(3).all(1))
    for j in (1,2,TICKS-1):
        at=steps[:,:,j]
        succeeds=at.eq(true)&((at!=REPORT)|good[:,:,j].eq(1.))
        q["fixed"+str(j)]=succeeds.all(1)
        q["raw"+str(j)]=good[:,1:6,j].eq(1.).all(1)
    p=scaled(response["probability"])
    early=scaled(response["begin"])
    assert p.shape==early.shape==(TEST,len(EVENTS),4)
    assert (p.amax(-1)==scaled(response["peak"])).all()
    target=F.one_hot(w.key,4).double().mean(-2)
    for a in (p,early):
        assert a.min()>=0 and (a.sum(-1)-1.).abs().max()<3.e-5
    risk=lambda a:(a-target).square().sum(-1)
    ls=-(p.clamp_min(1.e-5).log()*target).sum(-1)
    prob=p[:,0].gather(1,w.key[:,0])
    stable=p.argmax(-1)
    predicted=stable[:,1:].eq(w.key[:,1:,0])
    portion=prob.sum(1)
    q.update(pair_mass=portion,split=((prob>=.3)&(prob<=.7)).all(1)&(portion>=.9),
             minimum=prob.amin(1),settled=predicted[:,:2].all(1),
             corrected=predicted[:,2:4].all(1),unknown=predicted[:,-1],
             early_risk=risk(early).mean(1),risk=risk(p).mean(1),fork_risk=risk(p)[:,0],
             brier=(risk(p)+1.-target.square().sum(-1)).mean(1),
             fork_brier=risk(p)[:,0]+.5,log_loss=ls.mean(1),fork_log=ls[:,0],
             cosine=scaled(response["effect"]).mean(1),mismatch=scaled(response["unrelated"]).mean(1))
    q["separation"]=q["cosine"]-q["mismatch"]
    return {k:z.double().numpy() for k,z in q.items()}


RAW=("delay","excess","ask_time","void_time","priced","minimum","early_risk","risk","fork_risk",
     "brier","fork_brier","log_loss","fork_log","cosine","mismatch","separation")


def panel(data,meta,weights,table):
    assert all(z.shape==(TEST,) and np.isfinite(z).all() for z in data.values())
    keys=list(data)
    values=np.stack([data[k]*(1 if k in RAW else 100) for k in keys],1)
    avg=values.mean(0)
    lower,upper=np.percentile(weights @ values/TEST,[2.5,97.5],axis=0)
    for k,v,l,h in zip(keys,avg,lower,upper,strict=True):
        table.append(dict(**meta,quantity=k,mean=v,lower=l,upper=h))
    return dict(**meta,**dict(zip(keys,avg)))


def gates(item,arm):
    low=dict(ask=90,both=85,redirect=85,direct=90,absent=90,complete=75)
    high=dict(fake=5,overask=5,excess=2)
    fail=[k for k,v in low.items() if item[k]<v-1.e-7]+[k for k,v in high.items() if item[k]>v+1.e-7]
    extra=[]
    if arm!="N":
        extra=[k for k,v in dict(split=85,settled=90,corrected=90,unknown=90).items() if item[k]<v]
        if item["fork_brier"]>.55:
            extra.append("fork_brier")
    return dict(policy=int(not fail),forecast="" if arm=="N" else int(not extra),
                passed=int(not fail and not extra),failed="|".join(fail+extra))


def report():
    torch.set_num_threads(1)
    root=OUT/CODE
    tasks={(s,k):make(s,k) for s in SALTS for k in DECKS}
    for s in SALTS:
        u,v=tasks[s,"deep"],tasks[s,"phrasing"]
        assert torch.equal(u.key,v.key) and torch.equal(u.draw,v.draw)
        assert torch.equal(u.intro.pixels,v.intro.pixels)
    rows,intervals,comparisons,paired=[],[],[],[]
    order={}
    for tag in BODIES:
        doc=load(root/(tag+"_test.json"))
        assert tag==doc["tag"] and set(doc["models"])==set(ARMS)
        f,seed=tag[0],int(tag[-1])
        def info(arm):
            name=f+arm+str(seed)
            data=load(root/(name+"_fit.json"))
            assert data["tag"]==name and data["model"]==doc["models"][arm]
            assert data["practice"]["body"]==doc["body"] and data["seed"]==seed
            assert data["batch"]==BATCH and data["updates"]==UPDATES and data["histories"]==FIT
            assert sum(x["updates"] for x in data["curve"])==UPDATES
            return data
        fits=[info(a) for a in ARMS]
        for key in ("measured","order","input"):
            assert len({k["practice"][key] for k in fits})==1
        assert len({k["initial"] for k in fits})==1
        practice=fits[0]["practice"]
        code=practice["order"],practice["input"]
        assert order.setdefault(seed,code)==code
        cases={(r["salt"],r["kind"]):r for r in doc["panels"]}
        assert set(cases)==set(tasks) and len(cases)==len(doc["panels"])
        for (s,k),w in tasks.items():
            rec=cases[s,k]
            assert rec["proof"]==w.proof() and len(rec["snapshot"])==2
            physical=unpack(rec["report"],(10,))
            assert physical[...,0].max()<=3 and physical[...,1:4].max()<32 and physical[...,4:].max()<6
            samples=np.random.default_rng(s+117).multinomial(TEST,np.full(TEST,1./TEST),size=2000)
            data={}
            for arm in ARMS:
                val=judge(w,physical,rec["responses"][arm])
                data[arm]=val
                meta=dict(model=f+arm,seed=seed,salt=s,style=k)
                outcome=panel(val,meta,samples,intervals)
                rows.append(dict(**outcome,**gates(outcome,arm)))
            for a,b in (("P","V"),("J","P"),("J","S"),("J","N"),("P","R")):
                keys=("complete","individual","wrong","delay","split","risk","fork_brier",
                      "log_loss","cosine","separation")
                d={name:data[a][name]-data[b][name] for name in keys}
                meta=dict(model=f,seed=seed,salt=s,style=k,first=a,second=b)
                comparisons.append(panel(d,meta,samples,paired))
        print(tag,"checked",flush=True)
    for name,table in (("per_panel",rows),("intervals",intervals),
                       ("differences",comparisons),("paired",paired)):
        write(root/(name+".csv"),table)


if __name__=="__main__":
    report()
