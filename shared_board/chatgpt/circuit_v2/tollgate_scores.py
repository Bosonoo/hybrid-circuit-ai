"""TOLLGATE. Retrospective grouped prediction, conditioned on the archived writer."""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from itertools import product
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import giftbox_cases as task
import giftbox_grade as examiner
import tollgate as value
from tollgate import np,signature,IDS,ALL
import report


def extract(doc,rows):
    seen={}
    for v in rows["answers"]:
        d,j,s,r,t,q=key=tuple(v[k] for k in IDS)
        assert key not in seen
        unit=doc["actions"][f"{d}{s}{r}{t}{q}"]
        sig=unit["signals"][j]
        assert signature(sig)==v["signal"] and len(sig)==7
        assert v["chosen"]==(v["own"] if v["look"] else v["direct"])
        assert v["empty"]==v["direct"]
        original=task.choice(doc["inputs"][str(d)]["opening"][j])
        def old(action):
            msg=task.normalized(unit["answers"][action][j])
            return int(original>=0 and s and q>0 and msg==task.answers(original,0,r)[q])
        assert old("chosen")==v["obsolete"]
        score=dict(**v,old_view=old("own"),old_bare=old("direct"))
        seen[key]=(score,sig)
    keys=sorted(seen)
    assert keys==list(product(range(2),range(12),range(2),range(2),range(2),range(3)))
    outcomes,signals=zip(*(seen[key] for key in keys),strict=True)
    return keys,list(outcomes),np.array(signals,np.float64)


def audit(h,a,i,k,label,take,t):
    p=h/("v2giftbox"+k+a+str(i))
    path=p/(label+".json")
    ready=p/(label+"_restart.json")
    if not ready.is_file():
        return
    meta=take(path)
    file=p/(label+".private")
    data=file.read_bytes()
    assert sha256(data).hexdigest()==meta["text"]
    assert sha256((p/"settings.json").read_bytes()).hexdigest()==meta["settings"]
    doc=json.loads(data)
    rows,gate=examiner.summarize(doc,label)
    assert gate==meta["result"] and signature(rows)==meta["scores"]
    rec=take(ready)
    assert rec["input"]==sha256(path.read_bytes()).hexdigest()
    keys,items,x=extract(doc,rows)
    t["input"].append(dict(actor=a,seed=i,course=k,mode=label,receipt=signature(rec),
            raw=meta["text"],marks=meta["scores"],settings=meta["settings"],n=len(items),
            order=signature(keys),features=signature(x.tolist())))
    return keys,items,x


def summarize(keys,obs,volts,tag,table):
    assert set(volts)==set((*value.FITS,*value.PROBES))
    decisions={k:(v>0.).astype(int).tolist() for k,v in volts.items()}
    decisions.update(never=[0]*576,always=[1]*576,original=[v["look"] for v in obs])
    totals={}
    for k in ALL:
        totals[k],parts=value.measure(keys,obs,decisions[k])
        table["totals"].append(dict(**tag,arm=k,**totals[k]))
        table["parts"].extend(dict(**tag,arm=k,**row) for row in parts)
    assert totals["original"]["hit"]==sum(r["chosen"] for r in obs)
    assert totals["original"]["stale"]==sum(r["obsolete"] for r in obs)
    for k in ("both","product"):
        table["tests"].append(dict(**tag,arm=k,**value.grade(totals,k,decisions)))
    for j,(key,v) in enumerate(zip(keys,obs,strict=True)):
        # Commit a digest of the signals and exact votes before thresholding.
        table["trials"].append(dict(**tag,**dict(zip(IDS,key,strict=True)),
            **{k:v[k] for k in ("direct","own","ack","valid","different","exchange","look",
                                 "old_bare","old_view","signal","output")},
            **{"v_"+arm:float(volts[arm][j]) for arm in volts}))


def one(h,a,i,k,table,take):
    free=audit(h,a,i,k,"free",take,table)
    if not free:
        return
    keys,obs,x=free
    y=np.array([r["own"]-r["direct"] for r in obs],np.int64)
    fits=value.learn(x,y,keys,i)
    who=dict(actor=a,seed=i,course=k)
    for exam,means,vectors,metadata in fits:
        table["folds"].append(dict(**who,**metadata,blind=signature(means.tolist()),
            fee=value.FEE,ridge=value.RIDGE,seed_order=value.SEED+53*i+4*metadata["t"]+metadata["family"],
            **{name:signature(w.tolist()) for name,w in vectors.items()}))
    for mode in ("free","given"):
        proof=free if mode=="free" else audit(h,a,i,k,mode,take,table)
        if not proof:
            continue
        index,outcomes,current=proof
        assert keys==index
        summary=value.decide(current,fits)
        summarize(index,outcomes,summary,dict(**who,mode=mode),table)


def evidence(h,take):
    t=defaultdict(list)
    for i in (1,2,3):
        for a in task.PARENTS:
            for k in task.COURSES:
                one(h,a,i,k,t,take)
    return t


def emit():
    t=evidence(report.DATA,lambda p:report.read(p.relative_to(report.DATA)))
    for name,batch in t.items():
        for j in range(0,len(batch),950):
            report.output("tollgate_"+name+"_%02d.csv"%(1+j//950),batch[j:j+950])
    print("TOLLGATE",len(t["folds"]),len(t["trials"]),len(t["tests"]),sum(x["passed"] for x in t["tests"]))


if __name__=="__main__":
    emit()
