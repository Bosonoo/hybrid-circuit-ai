"""RELAYTIME. Pure recount on public numerical rows."""
from collections import defaultdict
from random import Random


def assign(rows,i):
    g=Random(496961+i)
    groups=defaultdict(list)
    for j,x in enumerate(rows):
        assert x["idx"]==j
        groups[x["panel"]].append(j)
    out={}
    for ids in groups.values():
        offset=g.randrange(1,len(ids))
        for j,k in zip(ids,ids[offset:]+ids[:offset],strict=True):out[j]=k
    return out


def reduce(actor,i,rows,depth,replayed):
    assert len(rows)==len(depth)==1632
    gru=actor=="bareequalres"
    schedule=assign(rows,i)
    base=1 if gru else 2
    policies={"gru":[1]*len(rows)}if gru else {"step"+str(d):[d]*len(rows)for d in range(1,9)}
    if not gru:
        policies["timed"]=[z["timed"]for z in rows]
        policies["blind"]=[z["blind"]for z in rows]
        policies["rotated"]=[rows[schedule[j]]["timed"]for j in range(len(rows))]
    collections=defaultdict(list)
    for j,x in enumerate(rows):
        p=x["panel"]
        collections[p].append(j)
        collections[p+"_"+x["kind"]].append(j)
        if p.endswith("_opening"):collections["openings"].append(j)
        if p in ("common","novel"):collections["joint"].append(j)
    assert len(collections["joint"])==576 and len(collections["location"])==576
    assert len(collections["openings"])==192
    if not gru:
        for k,idx in collections.items():
            if "_"in k:continue
            assert sorted(policies["timed"][j] for j in idx)==sorted(policies["rotated"][j]for j in idx)
    tests={}
    for method,picks in policies.items():
        def item(j):return depth[j][picks[j]]
        def ok(j,d):return depth[j][d]["ok"]
        def current(j):return item(j)["ok"]
        for label,idx in collections.items():
            groups=defaultdict(list)
            for j in idx:groups[rows[j]["block"]].append(current(j))
            complete=sum(all(z)for z in groups.values())
            old=[current(j)-ok(j,base)for j in idx]
            prior=[current(j)-ok(j,1)for j in idx]
            scores=dict(actor=actor,seed=i,mode=method,panel=label,n=len(idx),groups=len(groups),complete=complete,
                correct=sum(current(j)for j in idx),passes=sum(picks[j]for j in idx)if not gru else 0,
                repaired=old.count(1),spoiled=old.count(-1),gained=prior.count(1),lost=prior.count(-1),
                switched=sum(item(j)["response"]!=depth[j][max(1,picks[j]-1)]["response"]for j in idx),
                stable_wrong=sum((not current(j))and picks[j]>1 and item(j)["movement"]<=.01 for j in idx),
                quiet_change=sum(item(j)["extra"]for j in idx),
                ask=sum(item(j)["ask"]for j in idx),wrong_guess=sum(item(j)["guess"]and not current(j)for j in idx),
                silent=sum(item(j)["quiet"]for j in idx),ended=sum(item(j)["end"]for j in idx),
                **{"d"+str(q):sum(picks[j]==q for j in idx) if not gru else 0 for q in range(1,9)})
            tests[method,label]=scores
        assert len(collections["absent"])==len(collections["clear"])==48
        pairs=sum(current(a)*current(b)for a,b in zip(collections["absent"],collections["clear"],strict=True))
        tests[method,"absent"]["pairs"]=pairs
    for x in tests.values():x.setdefault("pairs",-1)
    decision=[]
    reference="gru"if gru else "step2"
    best=max(tests[m,"joint"]["correct"]for m in policies if m.startswith("step") or m=="gru")
    for mode in policies:
        def value(name,f="correct",a=mode):return tests[a,name][f]
        def remaining(q,a):return value(q,a=a)-value(q+"_job",a=a)
        count=value("joint")
        cost=value("joint","passes")
        jobs=value("common_job")>=90 and value("novel_job")>=75
        others=all(remaining(q,mode)>=remaining(q,reference)-2 for q in ("common","novel"))
        old=value("retain")>=value("retain",a=reference)-1 and value("retain","quiet_change")==0 and value("openings")>=190
        region=all(value("location_"+q)*5>=192*4 for q in ("job","tool","effect")) and value("location","complete")>=12
        ask=value("absent","pairs")>=40 and value("clear","ask")<=1
        shifted=value("joint",a="rotated")if not gru else -1
        low=mode=="timed" and count>=best-2 and count>=shifted+12 and cost<=1008
        gain=mode=="timed" and count>=max(best,shifted)+12 and cost<=2304
        decision.append(dict(actor=actor,seed=i,mode=mode,replay=replayed,joint=count,passes=cost,
                   best=best,rotated=shifted,job=int(jobs),other=int(others),prior=int(old),
                   location=int(region),clarify=int(ask),saving=int(low),quality=int(gain),
                   timing=int((low or gain)and jobs and others and old and replayed)))
    return list(tests.values()),decision
