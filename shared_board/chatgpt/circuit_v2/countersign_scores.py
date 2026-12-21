"""COUNTERSIGN. Compare contradiction and uncertainty on exactly matched GIFTBOX forks."""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import sys
import json
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import countersign as c
import tollgate_scores as parent
from countersign import old,signature,np


def observe(h,a,i,k,mode,take,t):
    scores=parent.audit(h,a,i,k,mode,take,t)
    if not scores:
        return
    keys,obs,x=scores
    payload=(h/("v2giftbox"+k+a+str(i))/(mode+".private")).read_bytes()
    assert sha256(payload).hexdigest()==t["input"][-1]["raw"]
    doc=json.loads(payload)
    match=c.evidence(keys,doc["inputs"],doc["actions"],i)
    t["input"][-1].update(match=signature(match.tolist()),signs=c.BITS,seed_bank=c.SEED,
                  width=c.D,training_permutation=signature(sorted(c.scramble(i).items())))
    return keys,obs,x,match


def report_one(keys,obs,volts,agree,tag,t):
    votes={k:(v>0.).astype(int).tolist() for k,v in volts.items()}
    votes.update(never=[0]*576,always=[1]*576,original=[u["look"] for u in obs])
    stats={}
    for k,actions in votes.items():
        total,slices=old.measure(keys,obs,actions)
        bounds=c.bounds(keys,obs,actions)
        assert total["random_expected"]==sum(x["random"] for x in bounds)
        assert total["hit"]==sum(x["raw"] for x in bounds)
        assert total["hit"]+sum(x["regret"] for x in bounds)==sum(x["fixed"] for x in bounds)
        append={w:sum(x[w] for x in bounds) for w in ("mixed","opportunity","selective","fixed","perfect",
                                                       "room","regret","unrestricted")}
        stats[k]=dict(**total,**append)
        t["totals"].append(dict(**tag,arm=k,**stats[k]))
        if k in ("seven","joint"):
            t["bounds"].extend(dict(**tag,arm=k,**x) for x in bounds)
        for r in slices:
            row=[x for x in bounds if x["t"]==r["t"] and x["q"]==r["q"]]
            assert len(row)==12
            t["slices"].append(dict(**tag,arm=k,**r))
        for q in range(3):
            subset=[u for u in slices if u["q"]==q]
            b=[u for u in bounds if u["q"]==q]
            same={s:sum(u[s] for u in subset) for s in ("n","look","hit","repair","spoil","stale","strict","tenths")}
            assert same["n"]==192
            t["questions"].append(dict(**tag,arm=k,q=q,**same,
                    random_gain=sum(x["raw"]-x["random"] for x in b),room=sum(x["room"] for x in b)))
    t["tests"].append(dict(**tag,**c.verdict(stats,votes)))
    for j,(key,v) in enumerate(zip(keys,obs,strict=True)):
        t["choices"].append(dict(**tag,**dict(zip(old.IDS,key,strict=True)),
                **{s:v[s] for s in ("direct","own","look","ack","valid","different","exchange",
                    "old_view","old_bare","signal","output")},cosine=float(agree[j,0]),exchange_cosine=float(agree[j,2]),
                **{"v_"+k:float(volts[k][j]) for k in volts}))


def one(h,a,i,k,t,take):
    free=observe(h,a,i,k,"free",take,t)
    if not free:
        return
    keys,obs,x,z=free
    gains=np.array([u["own"]-u["direct"] for u in obs])
    fits=c.practice(keys,x,z,gains)
    tag=dict(actor=a,seed=i,course=k)
    for _,_,details in fits:
        t["folds"].append(dict(**tag,**details))
    same=old.learn(x,gains,keys,i)
    for mode in ("free","given"):
        records=free if mode=="free" else observe(h,a,i,k,mode,take,t)
        if not records:
            continue
        index,outcomes,r,agree=records
        assert index==keys
        volts=c.predict(r,agree,fits)
        control=old.decide(r,same)["both"]
        np.testing.assert_allclose(volts["seven"],control,atol=1.e-10,rtol=1.e-10)
        np.testing.assert_array_equal(volts["seven"]>0.,control>0.)
        report_one(keys,outcomes,volts,agree,dict(**tag,mode=mode),t)


def evidence(h,take):
    t=defaultdict(list)
    for i in (1,2,3):
        for a in parent.task.PARENTS:
            for k in parent.task.COURSES:
                one(h,a,i,k,t,take)
    return t


def emit():
    t=evidence(report.DATA,lambda p:report.read(p.relative_to(report.DATA)))
    for title,data in t.items():
        for j in range(0,len(data),890):
            report.output("countersign_"+title+"_%02d.csv"%(1+j//890),data[j:j+890])
    print("COUNTERSIGN",len(t["folds"]),len(t["choices"]),len(t["tests"]),sum(x["passed"] for x in t["tests"]))


if __name__=="__main__":
    emit()
