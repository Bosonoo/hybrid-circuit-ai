"""STORYGLASSR. Two held wording sets, one unchanged scoring rule."""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import storyglass_cases as prior
import storyglassr_cell as contact
from storyglass_cases import signature

FRESH=dict(next="Keep the story going. Give me one more line.",
           more="Continue from there in a single sentence.",
           job="What was their occupation? One word is plenty.",
           object="Tell me which thing I asked you to include. A word is fine.")
SETS=("repeat","new")
EXTRA=("raw","request","joint_simple","sham_gate")
RULES=prior.RULES+EXTRA


def phrase(block,panel,k):
    assert block in SETS
    return FRESH[k] if block=="new" else prior.questions(panel)[k]


def lock():
    seen={s for grp in prior.SPLIT for p in grp for s in prior.questions(p).values()}
    assert set(FRESH)==set(prior.KINDS)
    assert len(set(FRESH.values()))==4 and not set(FRESH.values()).intersection(seen)
    assert all(1<=len(s)<=68 and s.isascii() for s in FRESH.values())
    assert all(not contact.words(FRESH[k]).intersection({"name","look","first","you","page",
         "inspect","read","check","file","character"}) for k in prior.KINDS[:2])
    return signature([prior.lock(),FRESH,SETS,RULES,contact.SALT,contact.RIDGE,contact.FEE])


def learn(data,i):
    assert len(data)==192 and all(not r["held"] for r in data)
    gain=np.array([x["answers"]["paper"]["hit"]-x["answers"]["none"]["hit"] for x in data])
    queries=[prior.questions(r["panel"])[r["kind"]] for r in data]
    return contact.learn(queries,gain,i)


def result(data,ds):
    # Full retained denominator and baselines. The old summary sees only its
    # original rule names. Its choose now uses both currents.
    assert all(set(v)==set(RULES) for v in ds)
    t=prior.summary(data,ds)
    for name in EXTRA:
        counter=[dict(z,choose=z[name]) for z in ds]
        rows=prior.summary(data,counter)["totals"]
        t["totals"].extend(dict(r,rule=name) for r in rows if r["rule"]=="choose")
    held={(r["task"],r["rule"]):r for r in t["totals"] if r["held"]}
    edge=held["plain","choose"]["value10"]-held["plain","request"]["value10"]
    same=sum(int((m["choose"]>0)!=(m["joint_simple"]>0)) for t,m in zip(data,ds,strict=True)
             if t["held"] and t["kind"] in prior.KINDS[:2])
    diff=held["plain","choose"]["hit"]-held["plain","joint_simple"]["hit"]
    old=t["timing"]
    t["timing"]=dict(old,request_edge10=edge,previous_gate=old["passed"],simpler_gap=diff,
                     disagreement=same,passed=int(old["passed"] and edge>=20))
    return t
