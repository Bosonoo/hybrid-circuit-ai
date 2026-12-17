"""R3LEXR. Audit physical training interventions, test outcomes and word twins."""
from pathlib import Path
import sys
import torch
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from lex_world import N,TRAIN,make,STYLES
from lrv_cell import CODE,SALTS,TAGS,OUT,ARMS,load,correct,CLAMPS
from canvas_report import write


def audit(fit,w):
    assert fit["proof"]==w.proof() and fit["histories"]==TRAIN
    y=torch.tensor(fit["responses"])
    assert y.shape==(TRAIN,CLAMPS,3,12)
    check=correct(y,w.targets[:,None,:3].expand(-1,CLAMPS,-1,-1)).all(-1)
    assert check.int().tolist()==fit["reward"]
    taken=torch.tensor(fit["draw"])
    rows=check.sum(-1)
    assert torch.equal(w.targets[:,0,0].eq(3),~w.offered[:,0])
    return dict(missing=int((~w.offered[:,0]).sum()),declined=int(y[:,0,0,0].eq(3).sum()),samples=TRAIN,unique=int(rows.eq(1).sum()),tie=int(rows.gt(1).sum()),
                failed=int(rows.eq(0).sum()),single=int(check[torch.arange(TRAIN),taken].sum()),
                trials=int(check.sum()),parameters=fit["added"])


def score(rec,w,arm):
    n=len(w.targets)
    def decode(x,target):
        y=torch.tensor(x["response"])
        change=torch.tensor(x["change"]).bool()
        assert y.shape==(n,3,12) and y[:,:,1].min()>=0 and y[:,:,1].max()<=8
        return correct(y,target),change,torch.tensor(x["launched"]).bool()
    stored=[]
    before=[]
    for j,row in enumerate(rec["visits"]):
        q,c,m=decode(row,w.targets[:,3*j:3*j+3])
        stored.append(q)
        before.append(c)
    grades=torch.stack(stored,1)
    actual=torch.stack(before,1)
    writes=w.permanent[:,[0,1,0]].bool()
    assert actual.shape==writes.shape==(n,3)
    full=grades.flatten(1).all(1)
    perfect=full&actual.eq(writes).all(1)
    both=perfect.view(-1,4).all(1).repeat_interleave(4)
    late=(grades[:,2].all(1)&actual[:,2].eq(writes[:,2]))
    other,change,_=decode(rec["opposite"],w.swapped_goal)
    alternate=other.all(1)
    branch=grades[:,0].all(1)&alternate
    stated=w.offered[:,0]
    opposite=w.opposed
    assert (not stated.any()) or (opposite.sum()*2==n)
    disagree=change!=actual[:,0]
    assert (writes.sum()*2==writes.numel()) or not writes.any()
    # Percentages of false and missed changes use eligible decisions
    # as denominator, averaged over exactly balanced quartets.
    commit=actual&~writes
    missed=~actual&writes
    zero=writes.sum()==0
    result=dict(proposed=grades[:,:,0].all(1),recalled=grades[:,:,1].all(1),
                unaffected=grades[:,:,2].all(1),returned=late,other_word=alternate,
                opposite=branch&opposite,contrast=disagree.eq(opposite),
                first=grades[:,0].all(1),second=grades[:,1].all(1),visit=full,
                changed=actual.eq(writes).all(1),complete=perfect,quartet=both,
                unwanted=commit.double().mean(1)*(1. if zero else 2.),
                omitted=missed.double().mean(1)*(0. if zero else 2.))
    if not zero:
        result["opposite"]=result["opposite"].double()*2.
    else:
        # No opposing target, so the column is not graded in this style.
        result["opposite"]=torch.zeros_like(perfect)
        result["contrast"]=torch.zeros_like(perfect)
    values={}
    if arm=="all":
        exchange=rec["controls"]["exchange"]
        erased=rec["controls"]["erase"]
        twin=torch.arange(n)^1
        switched,sw,_=decode(exchange,w.targets[twin,:3])
        lost=torch.tensor(erased["response"])
        stable=~torch.tensor(erased["change"]).bool()
        alias=w.targets[:,1].clone()
        # Replace each first edited answer with the underlying original
        # (the nonpermanent history in its pair has identical pixels).
        alias[:]=w.targets[torch.arange(n)//2*2,1]
        values.update(donor=switched.all(1)&sw.eq(writes[twin,0]),
                      erased_kept=stable&correct(lost[:,1],alias),
                      erased_declined=lost[:,0,0].eq(3))
    return result,values


def dist(values,meta,samples,rows):
    names=list(values)
    z=np.stack([x.double().numpy() for x in values.values()],1)
    # Bootstrap a complete four-history unit. The two demonstration
    # bits within the quartet are not independent worlds.
    unit=z.reshape(N//4,4,-1).mean(1)*100
    means=unit.mean(0)
    assert np.isfinite(unit).all() and means.min()>=0 and means.max()<=100+1.e-8
    lo,hi=np.percentile(samples @ unit,[2.5,97.5],axis=0)
    for q,m,l,h in zip(names,means,lo,hi,strict=True):
        rows.append(dict(**meta,quantity=q,mean=m,lower=l,upper=h))
    return dict(zip(names,means)),unit


def verdict(z,k,extra):
    floor=dict(proposed=90,recalled=90,unaffected=95,returned=90,complete=85,quartet=80)
    if k!="none":
        floor.update(opposite=85,contrast=90)
    else:
        floor.update(proposed=95,recalled=95)
    fail=[j for j,b in floor.items() if z[j]<b]
    fail.extend(j for j in ("unwanted","omitted") if z[j]>5)
    if extra:
        fail.extend(j for j,b in dict(donor=90,erased_kept=95,erased_declined=95).items() if extra[j]<b)
    return fail


def report():
    torch.set_num_threads(1)
    root=OUT/CODE
    panels,bounds,side,checks,diffs=[],[],[],[],[]
    cases={(s,k):make(s,k) for s in SALTS for k in STYLES}
    training={}
    for tag in TAGS:
        f,seed=tag[0],int(tag[-1])
        fit=load(root/(tag+"_fit.json"))
        exam=load(root/(tag+"_test.json"))
        assert fit["tag"]==exam["tag"]==tag
        train=make(715781+seed,"practice",TRAIN)
        assert training.setdefault(seed,(train.proof(),fit["draw"]))==(train.proof(),fit["draw"])
        checks.append(dict(model=f,seed=seed,**audit(fit,train)))
        for name in ARMS:
            key=load(OUT/"R3LEX"/(tag+"_fit.json"))["models"]["all"] if name=="prior" else fit["models"]["single" if name=="single" else "all"]
            assert exam["models"][name]==key
        records={(x["salt"],x["style"]):x for x in exam["panels"]}
        assert len(records)==len(exam["panels"]) and set(records)==set(cases)
        for (s,k),w in cases.items():
            d=records[s,k]
            assert w.proof()==d["proof"] and set(d["arms"])==set(ARMS)
            assert len({x["prefix"] for x in d["arms"].values()})==1
            random=np.random.default_rng(13791+s)
            boot=random.multinomial(N//4,np.full(N//4,4./N),size=2000)/(N//4)
            matrices={}
            for arm in ARMS:
                item=d["arms"][arm]
                result,controls=score(item,w,arm)
                meta=dict(model=f+arm,seed=seed,style=k,salt=s)
                cols=list(result)
                outcome,mat=dist(result,meta,boot,bounds)
                matrices[arm]=mat
                extra={}
                if controls:
                    extra,_=dist(controls,meta,boot,bounds)
                    side.append(dict(**meta,**extra))
                fail=verdict(outcome,k,extra)
                panels.append(dict(**meta,**outcome,bytes=item["bytes"],passed=int(not fail),failed="|".join(fail)))
            for comparator in ("prior","single","cut"):
                z=matrices["all"]-matrices[comparator]
                lo,hi=np.percentile(boot @ z,[2.5,97.5],axis=0)
                for q,m,l,h in zip(cols,z.mean(0),lo,hi,strict=True):
                    diffs.append(dict(model=f,seed=seed,style=k,salt=s,second=comparator,
                                      quantity=q,mean=m,lower=l,upper=h))
        print(tag,"checked",flush=True)
    for file,rows in (("per_panel",panels),("controls",side),("intervals",bounds),
                      ("differences",diffs),("training",checks)):
        write(root/(file+".csv"),rows)


if __name__=="__main__":
    report()
