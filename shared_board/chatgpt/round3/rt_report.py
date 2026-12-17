"""R3RETEACH. Reconstruct all visits from the public decisions."""
from pathlib import Path
import sys
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from rt_world import scene,SALTS,N,CODE,STYLES
from rt_cell import ARMS
from lex_cell import OUT,TAGS,correct,load
from canvas_report import write


def mark(w,rec,name):
    t=torch.arange(len(w.targets))
    def read(result,goal,need):
        y=torch.tensor(result["response"])
        assert y.shape==(len(t),3,12) and y[:,:,1].min()>=0 and y[:,:,1].max()<=8
        change=torch.tensor(result["change"]).bool()
        ok=correct(y,goal)
        win=ok.all(1)
        if need is not None:
            win=win&change.eq(need)
        return win,ok,change
    def triple(result,j,source,flag):
        return read(result,w.targets[source,3*j:3*j+3],w.permanent[:,flag].bool())
    bits=w.permanent.bool()
    prior=[]
    for j,old in enumerate(rec["old"]):
        prior.append(read(old,w.targets[t^(1<<j),j*3:j*3+3],~bits[:,j])[0])
    earlier=prior[0]&prior[1]
    a=triple(rec["visits"][0],0,t,0)
    b=triple(rec["visits"][1],1,t,1)
    c=triple(rec["visits"][2],2,t,0)
    # In the opposite tool, the source is unchanged and the queried
    # unrelated route still belongs to B. Only the latest bit changes.
    flip=t^(bits[:,0]!=bits[:,1]).long()
    other=triple(rec["tool"],2,flip,1)
    alt,_,_=read(rec["other"],w.swapped_goal,bits[:,0]^w.opposed)
    pair=a[0]&b[0]
    last=c[0]&other[0]
    primary=pair&c[0]
    successful=primary&earlier&other[0]&alt
    quartet=successful.view(-1,4).all(1).repeat_interleave(4)
    decisions=torch.stack([a[2],b[2],c[2],other[2]],1)
    need=bits[:,[0,1,0,1]]
    assert need.sum()*2==need.numel()
    unwanted=(decisions&~need).double().mean(1)*2
    missed=(~decisions&need).double().mean(1)*2
    status=dict(earlier=earlier,updated=pair,rival=alt,returned=c[0],switch=other[0],
                both=last,stream=primary,complete=successful,quartet=quartet,
                unwanted=unwanted,missed=missed)
    if name=="both":
        status["exchange"]=read(rec["exchange"],w.targets[t^1,6:9],~bits[:,0])[0]
    else:
        assert rec["exchange"] is None
    return status


def bootstrap(info,data,boot,rows):
    names=list(data)
    matrix=np.column_stack([v.detach().double().numpy() for v in data.values()])
    group=100.*matrix.reshape(-1,4,len(data)).mean(1)
    mean=group.mean(0)
    lo,hi=np.percentile(boot @ group,[2.5,97.5],axis=0)
    for k,m,l,h in zip(names,mean,lo,hi,strict=True):
        rows.append(dict(**info,quantity=k,mean=m,lower=l,upper=h))
    return dict(zip(names,mean))


def misses(scores):
    floor=dict(earlier=90,updated=90,rival=90,both=90,stream=85,complete=80,quartet=75)
    if "exchange" in scores:
        floor.update(exchange=90)
    return ([key for key,val in floor.items() if scores[key]<val]+
            [key for key in ("unwanted","missed") if scores[key]>5])


def report():
    torch.set_num_threads(1)
    root=OUT/CODE
    panels=[]
    bounds=[]
    changes=[]
    expectations={(s,k):scene(s,k) for s in SALTS for k in STYLES}
    for tag in TAGS:
        m=load(root/(tag+"_test.json"))
        assert m["tag"]==tag
        orig=load(OUT/"R3LEXR"/(tag+"_fit.json"))["models"]["all"]
        assert m["models"]=={arm:orig for arm in ARMS}
        seen={(x["salt"],x["style"]):x for x in m["panels"]}
        assert len(seen)==len(m["panels"]) and set(seen)==set(expectations)
        for (s,k),d in expectations.items():
            doc=seen[s,k]
            assert doc["proof"]==d.proof() and set(doc["arms"])==set(ARMS)
            draw=np.random.default_rng(7129+s)
            boot=draw.multinomial(N//4,np.full(N//4,4./N),size=2000)/(N//4)
            outcome={}
            for arm,rec in doc["arms"].items():
                meta=dict(model=tag[0]+arm,seed=int(tag[-1]),style=k,salt=s)
                outcome[arm]=mark(d.w,rec,arm)
                score=bootstrap(meta,outcome[arm],boot,bounds)
                bad=misses(score)
                panels.append(dict(**meta,**{key:score[key] for key in outcome["fifo"]},
                     exchange=score.get("exchange",""),active=np.mean(rec["active"]),
                     bytes=rec["bytes"],passed=int(not bad),failed="|".join(bad)))
            for arm in ARMS[:-1]:
                diff={k:outcome["both"][k].double()-v.double() for k,v in outcome[arm].items()}
                meta=dict(model=tag[0],seed=int(tag[-1]),style=k,salt=s,other=arm)
                bootstrap(meta,diff,boot,changes)
        print(tag,"checked",flush=True)
    for file,items in (("per_panel",panels),("intervals",bounds),("differences",changes)):
        write(root/(file+".csv"),items)


if __name__=="__main__":
    report()
