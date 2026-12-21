"""COUNTERSIGN. Does an echo of the submitted text conflict with a proposal?

A fixed-trace test. The first unspoken piece is recoverable from the
independently recorded direct branch. Later pieces are deliberately excluded.
"""
from collections import defaultdict
from hashlib import sha256
import math
import random
import numpy as np
import tollgate as old
from tollgate import signature

V,D,SEED=4096,32,819703
CODE=2.*np.random.Generator(np.random.PCG64(SEED)).integers(0,2,size=(V,D),dtype=np.uint8)-1.
BITS=sha256(CODE.astype("i1").tobytes()).hexdigest()
ARMS=("seven","single","joint","sham_training","absent","exchanged")


def trace(pieces):
    # Same pressure packet as TRIPWIRE. Submission contains no trailing marker.
    held=np.zeros(D)
    budget=1.
    for k in pieces:
        assert type(k) is int and (k==3 or 8<=k<V)
        budget*=.5
        held+=budget*CODE[k]
    return held


def alignment(held,first):
    incoming=trace((first,))
    scale=math.sqrt(float(held@held)*float(incoming@incoming))
    return float(held@incoming)/scale if scale else 0.


def first(response):
    if response["ids"]:
        return response["ids"][0]
    assert response["reason"]=="end"
    return 3


def scramble(seed):
    # One reassignment of complete submitted traces per opening family.
    rng=random.Random(SEED+4231*seed)
    result={}
    for b in range(4):
        keys=[(d,j) for d in (0,1) for j in range(b,12,4)]
        # A nonzero random shift of a randomly ordered family is a derangement.
        rng.shuffle(keys)
        shift=rng.randrange(1,len(keys))
        for i,k in enumerate(keys):
            result[k]=keys[(i+shift)%len(keys)]
    assert set(result)==set(result.values()) and all(k!=v for k,v in result.items())
    return result


def evidence(keys,inputs,actions,seed):
    bank={(int(d),j):trace(msg["ids"]) for d,v in inputs.items() for j,msg in enumerate(v["opening"])}
    order=scramble(seed)
    assert set(order)==set(bank)
    arr=[]
    for d,j,s,r,t,q in keys:
        candidate=first(actions[f"{d}{s}{r}{t}{q}"]["answers"]["direct"][j])
        vec=[alignment(bank[u],candidate) for u in ((d,j),order[d,j],(1-d,j))]
        arr.append(vec)
    return np.array(arr,dtype=np.float64)


def design(x,similarity):
    assert similarity.shape==(len(x),) and x.shape[1]==7
    full=np.column_stack([x,similarity])
    return np.hstack((full,x*similarity[:,None]))


def practice(keys,x,agree,gain):
    parts=[]
    for t in range(2):
        for b in range(4):
            train,exam=old.fold(keys,t,b)
            z=design(x[train],agree[train,0])
            sham=design(x[train],agree[train,1])
            methods=dict(seven=z[:,:7],single=z[:,:8],joint=z,sham_training=sham)
            w={name:old.ridge(data,gain[train]) for name,data in methods.items()}
            proof=dict(t=t,opening=b,signals=signature(z.tolist()),null=signature(sham.tolist()),
                      target=signature(gain[train].tolist()),order=signature(train),
                      **{k:signature(v.tolist()) for k,v in w.items()})
            parts.append((exam,w,proof))
    return parts


def predict(x,agree,parts):
    out={k:np.full(len(x),np.nan) for k in ARMS}
    for exam,w,_ in parts:
        ordinary=design(x[exam],agree[exam,0])
        flat=design(x[exam],np.zeros(len(exam)))
        swap=design(x[exam],agree[exam,2])
        for name in ARMS:
            params=w.get(name,w["joint"])
            z={"absent":flat,"exchanged":swap}.get(name,ordinary)
            out[name][exam]=z[:,:len(params)-1]@params[:-1]+params[-1]
    assert all(np.isfinite(s).all() for s in out.values())
    return out


def bounds(keys,obs,decisions):
    groups=defaultdict(list)
    for key,v,z in zip(keys,obs,decisions,strict=True):
        d,j,s,r,t,q=key
        groups[j,t,q].append((v["direct"],v["own"]-v["direct"],z))
    assert len(groups)==72 and all(len(b)==8 for b in groups.values())
    report=[]
    for (j,t,q),records in groups.items():
        base=sum(a for a,b,c in records)
        budget=sum(c for a,b,c in records)
        ranks=sorted((b for a,b,c in records),reverse=True)
        both=int(min(ranks)<max(ranks))
        mixed=int(0<budget<len(records))
        raw=base+sum(b*c for a,b,c in records)
        average=base+budget*sum(ranks)/8
        best=base+sum(ranks[:budget])
        # Free budget, selected with answer labels after the fact.
        oracle=base+sum(int(v>0) for v in ranks)
        assert raw<=best<=oracle and average<=best
        report.append(dict(j=j,t=t,q=q,baseline=base,look=budget,mixed=mixed,opportunity=both,
            selective=both*mixed,raw=raw,random=average,fixed=best,perfect=oracle,
            room=best-average,regret=best-raw,unrestricted=oracle-raw))
    return report


def verdict(counts,votes):
    v=counts["joint"]
    best=max(counts[k]["tenths"] for k in ("seven","sham_training","original","never","always"))
    improvement=v["tenths"]-best
    changed=sum(int(a!=b) for a,b in zip(votes["joint"],votes["absent"],strict=True))
    versus=v["tenths"]-counts["absent"]["tenths"]
    added=v["over_random"]
    keeps=v["visits"]>=max(counts[k]["visits"] for k in ("never","original"))
    safe=v["stale"]<=counts["original"]["stale"]
    useful=int(added>=2 and versus>=20 and changed>=12)
    return dict(changed=changed,vs_blank=versus/10,extra=improvement/10,
          per100=10*improvement/v["n"],random_gain=added,keeps=int(keeps),safe=int(safe),
          impact=useful,passed=int(useful and keeps and safe and improvement*100>=20*v["n"]))
