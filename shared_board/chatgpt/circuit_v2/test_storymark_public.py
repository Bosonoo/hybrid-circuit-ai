"""Recount STORYMARK using only public numbers. No imagery or author required."""
from pathlib import Path
from collections import defaultdict
import math
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from storymark_totals import ARMS,intake,summary
from test_propername_public import table
from linocut_totals import ok


def source(k):
    return list(table("storymark",k))


def key(q):
    return q["seed"],q["arm"]


def digest(x):
    assert re.fullmatch("[a-f0-9]{64}",x),x


def check(source=source):
    assert not sys.flags.optimize
    t=defaultdict(list)
    for k in ("fits","queries","turns","stories","sessions","bundles"):t[k]=source(k)
    fits={key(q)for q in t["fits"]}
    assert len(fits)==len(t["fits"]) and fits and len(t["queries"])==576*len(fits)
    seeds={i for i,a in fits}
    assert fits=={(i,a)for i in seeds for a in ARMS}
    losses=defaultdict(list)
    for z in source("losses"):
        losses[key(z)].append(z["step"])
        assert all(math.isfinite(float(z[x]))and float(z[x])>=0 for x in ("word","action","gradient"))
    assert set(losses)==fits
    for q in t["fits"]:
        i,a=key(q)
        assert losses[i,a]==list(range(1,513)) and q["lines"]==6144 and q["batch"]==64
        assert q["n"]==(27207 if a=="gru"else 26415)
        for k in ("fit","replay","study","held","result","after","before","method","shuffled","sampling"):
            digest(q[k])
        assert q["before"]!=q["after"]
        intake(t,i,a)
    for i in seeds:
        rows=[q for q in t["fits"]if q["seed"]==i]
        for field in ("study","held","input","sampling","memory","shuffled","parent"):
            assert len({q[field]for q in rows})==1
    for col in ("screen","intake"):assert t[col]==source(col),col
    policies={key(z):z["policy"]for z in t["bundles"]}
    visits=set()
    trial=set()
    for v in t["sessions"]:
        assert v["policy"]==policies[key(v)]and v["ticks"]>0
        for col in ("receipt","origin","restored","policy","method","forms","atlas"):digest(v[col])
        i,a=key(v)
        if v["phase"]=="write":
            trial.add((i,a))
            continue
        assert v["phase"]=="read"and key(v)in trial and key(v)not in visits
        visits.add(key(v))
        summary(t,i,a)
    assert len(t["stories"])==8*len(trial) and set(key(r)for r in t["turns"])<=visits
    for q in t["stories"]:
        count=q["mask"].bit_count()
        assert count==q["objects"]and q["subject"]==(q["mask"].bit_length()-1 if count==1 else -1)
        assert q["usable"]==q["credible"]*int(count==1)
        if q["credible"]:assert q["delivery"] and q["words"]>=25 and q["sentences"]>=3
    tests={(key(r),r["case"],r["branch"]):r for r in t["turns"]}
    assert len(tests)==len(t["turns"])
    for z in source("ink"):
        q=tests[key(z),z["case"],z["branch"]]
        assert z["marks"]==q["marks"] and z["qualified"]==(q["identified"]>>z["shape"])&1
        assert ok(dict(**z,presses=q["presses"],down=q["held"],late=q["late"],issue=q["fault"],
                       age=q["age"]))==z["qualified"]
    for z in t["turns"]:
        for k in ("chart","actions","ink","output","before","after","known"):digest(z[k])
        if z["snapshot"]:digest(z["snapshot"])
        if z["accepted"]:assert z["mode"]==(0 if z["goal"]==2 and z["tool"]==12 else z["goal"])
        assert z["effect"]==int(any(z[k]for k in ("marks","applied","attempts","typed","submitted")))
    for col in ("visits","decision"):assert t[col]==source(col),col
    print("STORYMARK",len(fits),"fits",len(trial),"sets of authors",len(visits),"completed trials",t["decision"])


if __name__=="__main__":
    assert sys.argv[1:]==["--public"]
    check()
