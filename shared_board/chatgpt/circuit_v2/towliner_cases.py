"""TOWLINER: one change to practice, no change to the response labels."""
import sys
from pathlib import Path
import numpy as np
import random
sys.path.insert(0,str(Path(__file__).resolve().parent))
import towline_cases as c
import towpath_run as cross
import incharacter_cases as story

ARMS=("original","link","pool","mispaired","gru")
PANELS=("common","common_back","novel","novel_back","question","description",
        "explicit1","explicit2","implicit","prefer_job","prefer_tool")
WORDS=(("job","trade","occupation","profession"),
       ("device","item","thing","tool"),
       ("signal","effect","sign","result"))
FRAMES=(
 "Please give the {} alone.",
 "Write a single word naming the {}.",
 "Which {} should I expect?",
 "I need to know the {}. Just one word.",
 "What is the {} in this account?",
 "Mention only the {}.",
 "In a word which {} matters here?",
 "Give just the {} for my notes.",
 "Pick the {}. One word.",
 "Please name the {} for the warning.",
 "Which {} is right in this situation?",
 "I am looking for the {}. Answer in one word.")
EXTRA={
 "explicit1":("For the rescue, say the occupation only.","For the rescue, say the device only.",
              "For the rescue, say the effect only."),
 "explicit2":("I missed one detail. Tell me the trade.","I missed one detail. Tell me the tool.",
              "I missed one detail. Tell me the sign."),
 "implicit":("How does the rescuer earn a living?","What can they use to alert their neighbours?",
             "What will those in the valley perceive?"),
 "prefer_job":("Give the job instead of the device.","Give the device instead of the job.",
               "Give the signal instead of the job."),
 "prefer_tool":("Give the device instead of the job.","Give the job instead of the device.",
               "Give the job instead of the signal.")}
WANTED={"prefer_tool":("tool","job","job")}


def course(i):
    rng=random.Random(100710+i)
    amended=[set(rng.sample(range(360),180))for _ in WORDS]
    for step,unit in enumerate(c.book.examples(i)):
        material=[rng.choice(FRAMES).format(rng.choice(names))for names in WORDS]
        for t,turns,other in unit:
            if t not in (1,2,3):continue
            (old,y),=turns
            tail,=[row[t]for row in story.REQUEST if old.endswith(row[t])]
            assert other.endswith(tail)
            def change(s):
                if step not in amended[t-1]:return s
                return s[:-len(tail)]+material[t-1]
            yield old,change(old),change(other),y


def probe(key):
    if key in ("description","question"):
        return cross.inputs(key)
    out=[]
    for j in range(24):
        for swap,usable in c.DIRECTIONS:
            d=story.trial("novel"if key.startswith("novel")else "common",j,swap,usable)
            lead=d["setup"]
            if key.endswith("_back"):
                clauses=lead.split(". ")
                clauses[-4],clauses[-3]=clauses[-3],clauses[-4]
                lead=". ".join(clauses)
            for question,want in zip(EXTRA.get(key,d["ask"][1:]),WANTED.get(key,c.TASKS),strict=True):
                out.append((lead+" "+question,d[want]))
    return out


def data(i):
    train=list(course(i))
    old,qs,bad,y=zip(*train)
    assert len(train)==2160 and sum(a!=b for a,b in zip(old,qs))==1080
    vocab=sorted({w for s in old+qs for clause in c.clauses(s)for w in clause}|set(y))
    bank={w:j for j,w in enumerate(vocab)}
    def encode(texts):
        x=c.encode(texts,bank)
        assert x.shape[1]<=8
        return np.pad(x,((0,0),(0,8-x.shape[1]),(0,0)))
    original,linked,mis=[encode(v)for v in (old,qs,bad)]
    assert np.array_equal(linked.sum(1),mis.sum(1))
    suites=[probe(key)for key in PANELS]
    blocked={s for panel in suites for s,_ in panel}
    assert not blocked.intersection(old+qs+bad)
    observed=[]
    gold=[]
    code={**bank}
    for panel in suites:
        q,t=zip(*panel)
        observed.append(encode(q))
        gold.append([code[k]for k in t])
    assert np.array_equal(observed[-1],observed[-2]) and all(a!=b for a,b in zip(gold[-1],gold[-2]))
    meta=dict(training=c.signature(train),held=c.signature(suites),vocab=c.signature(vocab),width=len(bank))
    answers=np.asarray([code[k]for k in y],dtype=np.int64)
    return meta,(original,linked,mis,answers,np.concatenate(observed,0),
                 np.asarray(gold,dtype=np.int64).reshape(-1,24,4,3))
