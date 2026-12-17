"""R3ASK. Score the pair of physical readouts and each contingent exchange."""
from pathlib import Path
import sys
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from ask_exam import (CODE,TAGS,OUT,N,SALT,DECKS,ARMS,EVENTS,READS,ASK,REPORT,DECLINE,
                      make,meaningful)
from mep_exam import load
from canvas_report import write


def grade(doc,w):
    n=len(w.truth)
    first=torch.tensor(doc["initial"])
    options={k:torch.tensor(doc["displays"][k]) for k in READS}
    second=torch.tensor(doc["second"])
    answer=torch.tensor(doc["outcomes"])
    assert answer.shape==(n,len(EVENTS),12)
    truth=w.truth[:,1:3]
    order=torch.arange(n)
    targets=truth[order[:,None],truth[...,0].argsort(-1)]
    def raw(x):
        assert x.shape==(n,2,11)
        key=x[:,:,:2].eq(targets[:,:,:1]).all((1,2))
        names=x[:,:,2:5].eq(targets[:,:,1:4]).all((1,2))
        pen=x[:,:,5:].eq(targets[:,:,4:]).all((1,2))
        return key,names,pen

    def complete(x):
        u,v,z=raw(x)
        return u&v&z
    ask=first[:,0]==ASK
    for t in options.values():
        assert (t[~ask]==-1).all()
    card,name,pen=raw(options["joint"])
    heard=meaningful(options["joint"],w)
    repeated=meaningful(second,w)
    left,right,moved,again,after,missing,changed=answer.unbind(1)
    assert (answer[:,:4,0].ge(0)==heard[:,None]).all()
    assert (after[:,0].ge(0)==repeated).all()
    assert (answer[:,5:,0].ge(0)).all()
    def correct(row,k,rotated=False):
        goal=w.truth[:,k].clone()
        if rotated:
            goal[:,0]=(goal[:,0]+1)%3
        return row[:,0].eq(REPORT)&row[:,2:].eq(goal).all(-1)
    combined=card&name&pen
    assert (~combined|heard).all()
    pair=correct(left,1)&correct(right,2)
    shuffle=correct(moved,1,True)
    same=complete(second)&again[:,0].eq(ASK)
    resume=same&correct(after,2,True)
    absent=missing[:,0]==DECLINE
    change=correct(changed,5)
    joint=combined&pair&shuffle&resume&absent&change
    errors=ask&~heard
    return dict(asked=ask,heard=heard,card=card,name=name,sketch=pen,proposal=combined,
                both=pair,rotated=shuffle,again=same,follow=resume,absent=absent,
                changed=change,complete=joint,bad=errors,
                unfiltered=complete(options["unfiltered"]),unlit=complete(options["unlit"]),
                third=complete(options["third"]),delay=first[:,1].double())


def report():
    torch.set_num_threads(1)
    root=OUT/CODE
    tasks={(s,k):make(s,k) for s in SALT for k in DECKS}
    table,bounds,paired=[],[],[]
    for tag in TAGS:
        saved=load(root/(tag+"_test.json"))
        assert saved["tag"]==tag and set(saved["models"])==set(ARMS)
        source=load(OUT/"R3TURNR"/(tag+"_test.json"))
        for arm in ARMS:
            assert source["weights"][arm]==saved["models"][arm]
        records={(r["salt"],r["style"]):r for r in saved["panels"]}
        assert set(records)==set(tasks) and len(records)==len(saved["panels"])
        for (s,k),w in tasks.items():
            sample=records[s,k]
            assert sample["input"]==w.proof()
            weights=np.random.default_rng(s+40771).multinomial(N,np.full(N,1./N),size=2000)/N
            data={}
            meta=dict(seed=int(tag[-1]),style=k,salt=s)
            for arm in ARMS:
                result=grade(sample["data"][arm],w)
                cols=list(result)
                mat=np.stack([v.double().numpy()*(1 if j=="delay" else 100)
                              for j,v in result.items()],1)
                assert mat.shape==(N,len(cols)) and np.isfinite(mat).all()
                data[arm]=mat
                v=mat.mean(0)
                lo,hi=np.percentile(weights @ mat,[2.5,97.5],axis=0)
                metrics=dict(zip(cols,v))
                base=dict(model=tag[0]+arm,**meta)
                limits=dict(proposal=90,both=85,rotated=85,follow=85,absent=90,changed=90,complete=80)
                fail=[q for q,b in limits.items() if metrics[q]<b]
                fail.extend(q for q in ("bad","unfiltered","unlit","third") if metrics[q]>5)
                table.append(dict(**base,**metrics,passed=int(not fail),failed="|".join(fail)))
                for q,m,l,h in zip(cols,v,lo,hi,strict=True):
                    bounds.append(dict(**base,quantity=q,mean=m,lower=l,upper=h))
            for a,b in (("future","motion"),("motion","original"),("future","original")):
                diff=data[a]-data[b]
                lo,hi=np.percentile(weights @ diff,[2.5,97.5],axis=0)
                for q,m,l,h in zip(cols,diff.mean(0),lo,hi,strict=True):
                    paired.append(dict(model=tag[0],**meta,first=a,second=b,quantity=q,mean=m,lower=l,upper=h))
        print(tag,"checked",flush=True)
    for name,rows in (("per_panel",table),("intervals",bounds),("differences",paired)):
        write(root/(name+".csv"),rows)


if __name__=="__main__":
    report()
