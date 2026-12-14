"""TA. A name-free comparison of the rest of a follow-up."""
from collections import defaultdict
import argparse
from pathlib import Path
import re
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import HERE,WORK,load_json,save_json,Q,A,W,L,words,print_words
from companion import Session,load
from project import Spoken
from speak import answer
from train import setup,clock
from topic_test import pairs as old,signature,outcomes
from assess import names,has

SALT = 390129
FORMS = ("Can we talk about the {w}?", "I want to ask about the {w} today.")
LABELS = "NLFAV"


def pattern(items):
    options = "|".join(re.escape(x) for x in sorted(items,key=len,reverse=True))
    return re.compile(r"\b(?:(?:an?|the)\s+)?(?:"+options+r")\b",re.I)


def anonymous(example,other):
    original = example["answer"]
    prompt = example["follow"]
    marker = "they" if has(prompt,"they") or has(prompt,"them") else "it"
    if not names(original,example):
        return None
    def insert(match):
        return marker.capitalize() if match.start()==0 else marker
    text = pattern(example["words"]+other["words"]).sub(insert,original)
    if names(text,example) or names(text,other) or len(words(text))>=A:
        return None
    return print_words(words(text))


def make(d,p):
    prior = old(d,p)
    previously = prior["paired"]
    def ident(a,b):
        return tuple(sorted((a["words"][0],b["words"][0])))
    ids = {ident(a,b) for a,b in zip(previously,previously[len(previously)//2:])}
    index = defaultdict(list)
    for item in prior["old"]:
        index[item["follow"]].append(item)
    key = lambda s:tuple(w.lower() for w in words(s) if w[0].isalpha())
    practice = {key(q) for q,a,f in d["ordinary"]}|{key(f[2]) for q,a,f in d["ordinary"] if f}
    rng = np.random.default_rng(SALT)
    picked = []
    # Avoid repeated subject pairings where possible. No reference
    # sentences are examined until the pair list is final.
    for prompt,group in sorted(index.items()):
        choices = []
        for _ in range(24):
            rng.shuffle(group)
            candidate = list(zip(group[::2],group[1::2]))
            choices.append((sum(ident(*duo) in ids for duo in candidate),candidate))
        picked.extend(min(choices,key=lambda z:z[0])[1])
    log = []
    for a,b in picked:
        assert a["follow"]==b["follow"]
        start = []
        for x,y in ((a,b),(b,a)):
            assert not names(x["words"][0],y)
            plural = has(x["follow"],"they") or has(x["follow"],"them")
            noun = x["words"][-int(plural)]
            lines = [s.format(w=noun) for s in FORMS]
            for s in lines:
                assert len(words(s))<=Q and key(s) not in practice and names(s,x) and not names(s,y),s
            start.append(dict(words=x["words"],first=lines,reference=x["answer"],
                              stripped=anonymous(x,y)))
        t,u = [x["stripped"] for x in start]
        # Retain numbers in the identity check. Answers equal apart
        # from punctuation and case are excluded but counts do matter.
        canon = lambda q:tuple(v.lower() for v in words(q) if v[0].isalnum())
        valid = bool(t and u and canon(t)!=canon(u))
        log.append(dict(both=start,question=a["follow"],repeated=ident(a,b) in ids,eligible=valid))
    return log


def vectors(rows):
    n = len(rows)
    pairs = [x["both"][i] for i in (0,1) for x in rows]
    y = np.flatnonzero([x["eligible"] for x in rows])
    assert len(pairs)==2*n
    return pairs,np.concatenate((y,y+n))


def exchange(state,key):
    m = state.matrix
    n = len(m)//2
    if key=="N":
        return state
    if key=="V":
        return state._replace(voltage=state.voltage.roll(n,0))
    swapped = m.roll(n,0)
    if key=="A":
        return state._replace(matrix=swapped)
    a,b = (swapped,m) if key=="L" else (m,swapped)
    return state._replace(matrix=torch.cat((a[...,:W*L],b[...,W*L:]),-1))


def score(agent,rows,form):
    pairs,y = vectors(rows)
    n = len(rows)
    start = [x["first"][form] for x in pairs]
    second = [x["question"] for x in rows]*2
    first,state,_ = agent.live(start)
    assert torch.equal(exchange(exchange(state,"L"),"F").matrix,exchange(state,"A").matrix)
    record = {}
    win = len(y)//2
    # Only these two shortened strings enter the likelihood calculation.
    candidates = torch.tensor([answer(agent.c,pairs[j]["stripped"]) for j in y],dtype=torch.int32)
    example = int(y[0])
    samples = [dict(opening=start[j],first=first[j],index=example,outputs={}) for j in (example,n+example)]
    for k in LABELS:
        prior = exchange(state,k)
        turn = agent.step(second,prior)
        free,extra = agent.generate(turn)
        results = outcomes([dict(x,answer=x["reference"]) for x in pairs],free,extra["finished"],True)
        for i,j in enumerate((example,n+example)):
            samples[i]["outputs"][k] = [free[j],extra["finished"][j]]
        probe = turn._replace(context=turn.context[y],spelling=turn.spelling[y])
        def force(target):
            p = agent.net.logprob(probe,target,agent.fixed)
            likelihood = (p.double()*target[...,0].ne(0)).sum(1)
            assert likelihood.isfinite().all()
            return likelihood.tolist()
        results.update(own=force(candidates),other_score=force(candidates.roll(win,0)))
        record[k] = results
    return record,samples


@torch.inference_mode()
def evaluate(name,d,rows):
    c = Spoken(d)
    net,meta = load(name,c,"cpu","I1R")
    agent = Session(net,c)
    data = dict(started=clock(),name=name,meta=meta,inputs=signature(rows),
                salt=SALT,source="I1R",examples=[],measure=[])
    for k in range(2):
        result,examples = score(agent,rows,k)
        data["measure"].append(result)
        data["examples"].append(examples)
    data["ended"] = clock()
    save_json(WORK/f"TA_{name}_result.json",data,compact=True)
    print(clock(),name,"recorded",flush=True)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names",nargs="+")
    args = ap.parse_args()
    setup("cpu")
    d,p = [load_json(WORK/f"{v}.json") for v in ("practice","panels")]
    rows = make(d,p)
    print("pairs",len(rows),"same",sum(x["repeated"] for x in rows),
          "eligible",sum(x["eligible"] for x in rows),signature(rows))
    if args.names==["check"]:
        print(next(x for x in rows if x["eligible"]))
        c = Spoken(d)
        for item in rows:
            if item["eligible"]:
                for side in item["both"]:
                    assert not any(names(side["stripped"],v) for v in item["both"])
                    assert len(answer(c,side["stripped"]))==A
    else:
        save_json(WORK/"TA_prompts.json",rows)
        for name in args.names:
            evaluate(name,d,rows)
