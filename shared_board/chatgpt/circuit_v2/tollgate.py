"""TOLLGATE. Value a look at the draft from the writer's own paired consequences.

Only the seven electrical signals cross the decision boundary. A retrospective
cross-fit on fixed replies. No actor, reference lookup or training at deployment.
"""
from collections import defaultdict
import random
import numpy as np
from giftbox_cases import signature

SEED=43120751
FEE=.1
RIDGE=1.
OBS=("printed","permission","peak","gap","stop","collision","entropy")
FITS=("question","confidence","both","shuffle","product")
PROBES=("flat","flat_product")
ALL=("never","always","original",*FITS,*PROBES)
IDS=("d","j","switch","route","t","q")


def features(x,name):
    assert x.ndim==2 and x.shape[1]==7 and np.isfinite(x).all()
    if name=="question":
        return x[:,:2]
    if name=="confidence":
        return x[:,2:]
    if name in ("both","shuffle"):
        return x
    assert name=="product"
    return np.hstack((x,(x[:,:2,None]*x[:,None,2:]).reshape(len(x),10)))


def ridge(training,outcomes):
    x=np.ascontiguousarray(training,dtype=np.float64)
    assert len(x)==len(outcomes) and x.ndim==2
    y=np.asarray(outcomes,dtype=np.float64)-FEE
    mean=x.mean(0)
    spread=x.std(0).clip(min=1e-5)
    v=(x-mean)/spread
    w=np.linalg.solve(v.T@v+RIDGE*np.eye(x.shape[1]),v.T@(y-y.mean()))
    w=w/spread
    return np.append(w,y.mean()-mean@w)


def fold(keys,t,b):
    train=[i for i,x in enumerate(keys) if x[4]!=t and x[1]%4!=b]
    exam=[i for i,x in enumerate(keys) if x[4]==t and x[1]%4==b]
    assert len(train)==216 and len(exam)==72
    assert not {keys[j][1] for j in train}&{keys[j][1] for j in exam}
    assert not {keys[j][4] for j in train}&{keys[j][4] for j in exam}
    return train,exam


def shuffled(keys,indices,seed):
    by=defaultdict(list)
    for i,j in enumerate(indices):
        by[keys[j][4:]].append(i)
    assert len(by)==3 and all(len(v)==72 for v in by.values())
    order=list(range(len(indices)))
    rng=random.Random(seed)
    for a in by.values():
        dst=a.copy()
        rng.shuffle(dst)
        for j,k in zip(a,dst,strict=True):
            order[j]=k
    assert sorted(order)==list(range(len(order)))
    return order


def learn(x,y,keys,seed):
    assert len(keys)==len(set(keys))==576 and len(x)==len(y)==576
    folds=[]
    for t in range(2):
        for b in range(4):
            train,exam=fold(keys,t,b)
            perm=shuffled(keys,train,SEED+53*seed+4*t+b)
            z=x[train]
            g=y[train]
            vec={k:ridge(features(z,k),g[perm] if k=="shuffle" else g) for k in FITS}
            details=dict(t=t,family=b,n=len(train),exam=len(exam),
                practice=signature([keys[u] for u in train]),held=signature([keys[u] for u in exam]),
                positives=int((g>0).sum()),negatives=int((g<0).sum()),order=signature(perm),
                signals=signature(z.tolist()),targets=signature(g.tolist()))
            folds.append((exam,z.mean(0)[2:],vec,details))
    return folds


def decide(x,parameters):
    # No task, action, answer, original vote, endpoint or branch enters this call.
    assert x.shape==(576,7)
    volts={k:np.full(len(x),np.nan) for k in (*FITS,*PROBES)}
    covered=np.zeros(len(x),int)
    for exam,means,ws,_ in parameters:
        covered[exam]+=1
        test=x[exam]
        intervention=test.copy()
        intervention[:,2:]=means
        for k,w in ws.items():
            volts[k][exam]=features(test,k)@w[:-1]+w[-1]
            if k in ("both","product"):
                tag="flat" if k=="both" else "flat_product"
                volts[tag][exam]=features(intervention,k)@w[:-1]+w[-1]
    assert np.all(covered==1) and all(np.isfinite(v).all() for v in volts.values())
    return volts


def measure(keys,obs,votes):
    # Examiner only. Match the action count within each question and initial request.
    by=defaultdict(list)
    visits=defaultdict(list)
    sections=defaultdict(list)
    for key,x,look in zip(keys,obs,votes,strict=True):
        d,j,s,r,t,q=key
        assert look in (0,1)
        first=x["direct"]
        answer=x["own"] if look else first
        fixed=(1-first)*answer
        spoiled=first*(1-answer)
        rec=dict(n=1,look=look,valid=x["valid"],hit=answer,repair=fixed,spoil=spoiled,
             useful=int(x["own"]>first),accepted=x["ack"]*answer,
             stale=x["old_view"] if look else x["old_bare"],
             strict=int(q==0 and fixed and x["different"] and x["exchange"]),
             empty=look-fixed-spoiled)
        by[j,t,q].append((rec,x))
        visits[d,j,s,r].append(rec)
        sections[t,q,s].append(rec)
    assert len(by)==72 and all(len(v)==8 for v in by.values())
    assert len(visits)==96 and all(len(v)==6 for v in visits.values())
    assert len(sections)==12 and all(len(v)==48 for v in sections.values())
    random_hit=0.
    for k,rows in by.items():
        # Uniformly assign L checks across the eight matched branches.
        # Use the exact expected correct count, including negative benefits.
        delta=sum(o["own"]-o["direct"] for _,o in rows)
        random_hit+=sum(o["direct"] for _,o in rows)+sum(x["look"] for x,_ in rows)*delta/8
    def total(items):
        summary={k:int(sum(x[k] for x in items)) for k in items[0]}
        summary["tenths"]=10*summary["hit"]-summary["look"]
        return summary
    fields=[dict(t=t,q=q,switch=s,**total(rows)) for (t,q,s),rows in sorted(sections.items())]
    stats=total([x for rows in sections.values() for x in rows])
    whole={k:int(all(r["accepted"] for r in v)) for k,v in visits.items()}
    starts={(d,j):int(all(whole[d,j,s,r] for s in (0,1) for r in (0,1))) for d in (0,1) for j in range(12)}
    return dict(**stats,random_expected=random_hit,over_random=stats["hit"]-random_hit,
            raw=sum(int(all(r["hit"] for r in v)) for v in visits.values()),
            visits=sum(whole.values()),starts=sum(starts.values())),fields


def grade(all_counts,who,votes):
    assert who in ("both","product")
    ref="flat" if who=="both" else "flat_product"
    c=all_counts[who]
    against=("original","always","never","question","confidence","shuffle")
    best=max(all_counts[k]["tenths"] for k in against)
    delta=c["tenths"]-best
    margin=100.*delta/(10*c["n"])
    changed=sum(int(x!=y) for x,y in zip(votes[who],votes[ref],strict=True))
    improvement=c["tenths"]-all_counts[ref]["tenths"]
    held=c["visits"]>=max(all_counts[k]["visits"] for k in ("original","never"))
    safe=c["stale"]<=all_counts["original"]["stale"]
    better=int(delta*100>=20*c["n"] and held and safe)
    causal=int(changed>=12 and improvement>=20 and c["over_random"]>=2)
    return dict(against=best,added_tenths=delta,per100=margin,changed=changed,vs_flat=improvement/10.,
            retained=int(held),safe=int(safe),gain=better,uses_confidence=causal,passed=better*causal)
