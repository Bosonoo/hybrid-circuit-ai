"""R3FOLIO. Rebuild all blinded labels and count per paired history."""
from pathlib import Path
import sys
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from folio_cell import CODE,TAGS
from folio_words import PRACTICE,INKS,UNKNOWN,SILENT
from folio_world import Cases,PAIRS,N,STYLES,SALTS,LAWS,task_width
from folio_fit import UPDATES,BATCH,OUT
from canvas_report import read,write


def decode(rows):
    assert len(rows)==N and all(set(s)<=set("01234567") for s in rows)
    return np.array([[int(x) for x in s] for s in rows])


def pairs(v):
    return np.asarray(v,float).reshape(2,PAIRS).mean(0)


def results(doc,w):
    assert doc["proof"]==w.stamp and set(doc["reply"])==set(LAWS)
    assert doc["final"]["ordinary"]==doc["final"]["permute"]
    y=w.labels().numpy()
    earlier=w.tape.initial[:,0].numpy()
    claim=w.tape.claim.numpy()
    attention=w.tape.asks.numpy()
    phase=w.tape.phases.numpy()
    item=w.tape.facts.numpy()
    final=phase==4
    changed=final&(item==0)
    retained=final&~changed
    names=w.tape.batch.hit.numpy()
    denial=names.any(-1)&~claim
    route={k:decode(s) for k,s in doc["reply"].items()}
    assert all(p.shape==y.shape for p in route.values())
    prior=np.roll(y,PAIRS,axis=0)
    take=lambda v,q:v[q].reshape(N,-1)
    equal=lambda v,q:pairs(take(v==y,q).mean(-1))
    joint=lambda v,q:take(v==y,q).all(-1).reshape(2,PAIRS).min(0).astype(float)
    z=route["ordinary"]
    assert np.all(y[changed]!=prior[changed]) and (y[changed]!=earlier).all()
    lab=route["permute"]
    corrected=np.where(lab<INKS,(lab-1)%INKS,lab)
    donor=np.roll(route["exchange"],PAIRS,axis=0)
    write=np.asarray(doc["write"])/10000.
    addr=np.asarray(doc["address"])
    assert addr.shape==write.shape==y.shape and write.min()>=0 and write.max()<=1
    width=task_width(w.style)
    idx=take(addr,final)
    order=take(item,final)
    ask=np.take_along_axis(idx,np.argsort(order),axis=1)
    order=take(item,phase==2)
    first=np.take_along_axis(take(addr,phase==2),np.argsort(order),axis=1)
    order=take(item,claim)[:,:width]
    source=np.take_along_axis(take(addr,claim)[:,:width],np.argsort(order),axis=1)
    apart=np.asarray([len(np.unique(row))/width for row in ask])
    q=dict(before=equal(z,phase==2),untold=equal(z,phase==1),
           kept_no=equal(z,phase==3),changed=equal(z,changed),retained=equal(z,retained),
           quiet=equal(z,~attention),stale=pairs(z[changed]==earlier),
           final=equal(z,final),joint=joint(z,final),all=joint(z,np.ones_like(final)),
           both=joint(z,changed),donor=joint(donor,changed),cut=joint(route["cut"],changed),
           swap=joint(route["exchange"],changed),content=joint(corrected,changed),
           permuted=joint(lab,changed),always=equal(route["all"],final),
           peak_only=equal(route["winner"],final),echo=equal(route["echo"],final),
           writes=pairs(take(write,claim).mean(1)),forbidden=pairs(take(write,denial).mean(1)),
           address=pairs((ask==source).mean(1)),repeat=pairs((ask==first).mean(1)),
           distinct=pairs(apart),overlap=pairs(doc["rival"]))
    q["loss"]=q["both"]-q["cut"]
    q["benefit"]=q["final"]-q["always"]
    return q


def marks(k):
    if k in ("ordinary","cross","different"):
        return dict(before=85,untold=90,kept_no=90,changed=90,retained=90,
            quiet=95,joint=70,donor=75,loss=50,content=75),dict(stale=5)
    return dict(changed=80,retained=80,quiet=90,donor=60,loss=50),dict(stale=10)


def record(values,tag,salt,kind,interval):
    marker=dict(model=tag[:2],seed=int(tag[-1]),salt=salt,style=kind)
    rng=np.random.default_rng(salt+53233)
    sample=rng.multinomial(PAIRS,np.full(PAIRS,1./PAIRS),2000)
    row={}
    for k,v in values.items():
        assert v.shape==(PAIRS,) and np.isfinite(v).all()
        row[k]=100*v.mean()
        a,b=np.percentile(sample @ v*100/PAIRS,[2.5,97.5])
        interval.append(dict(**marker,quantity=k,score=row[k],low=a,high=b))
    minima,maxima=marks(kind)
    missed=[k for k,c in minima.items() if row[k]<c]+[k for k,c in maxima.items() if row[k]>c]
    return dict(**marker,**row,passed=int(not missed),failed="|".join(missed))


def report():
    torch.set_num_threads(1)
    table,interval,delta=[],[],[]
    root=OUT/CODE
    worlds={(s,k):Cases(s,k) for s in SALTS for k in STYLES}
    fits={tag:read(root/(tag+"_fit.json")) for tag in TAGS}
    for seed in "123":
        cases=[v for tag,v in fits.items() if tag[-1]==seed]
        assert len({x["practice"] for x in cases})==1
        n=[x["parameters"] for x in cases]
        assert max(n)/min(n)<1.01
    arms={}
    for tag,a in fits.items():
        doc=read(root/(tag+"_test.json"))
        assert tag==a["tag"]==doc["tag"] and a["model"]==doc["model"]!=a["initial"]
        assert a["seed"]==int(tag[-1]) and a["batch"]==BATCH and a["examples"]==PRACTICE
        assert a["steps"]==UPDATES==sum(v["count"] for v in a["curve"])
        for (s,k),w in worlds.items():
            x=results(doc["panels"][f"{s}_{k}"],w)
            arms[tag,s,k]=x
            table.append(record(x,tag,s,k,interval))
        print(tag,sum(v["passed"] for v in table[-len(worlds):]),"of",len(worlds))
    for (s,k) in worlds:
        for tag in TAGS:
            if tag[1]!="P":
                continue
            p,q=arms[tag,s,k],arms[tag[0]+"F"+tag[-1],s,k]
            for col in p:
                x=p[col]-q[col]
                sims=np.random.default_rng(s+7817).choice(x,(2000,PAIRS)).mean(1)*100.
                lo,hi=np.percentile(sims,[2.5,97.5])
                delta.append(dict(model=tag[0],seed=tag[2],salt=s,style=k,quantity=col,
                                  difference=100*x.mean(),low=lo,high=hi))
    write(root/"per_panel.csv",table)
    write(root/"intervals.csv",interval)
    write(root/"product_minus_flat.csv",delta)


if __name__=="__main__":
    report()
