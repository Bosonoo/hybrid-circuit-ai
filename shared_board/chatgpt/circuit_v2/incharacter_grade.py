"""Examiner only. No lookup here can pass an answer back into the writer."""
import re
from pathlib import Path
import sys
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parent))
import incharacter_cases as c
import incharacter_lesson as d


def ngrams(text,k):
    w=c.words(text)
    return list(zip(*(w[j:] for j in range(k))))


def sentences(t):
    return [" ".join(c.words(s)) for s in re.split(r"[.!?]+",t) if c.words(s)]


def corpus(i):
    # These are only the new synthetic practice completions.
    complete=set()
    lines=set()
    grams=set()
    starts=set()
    for batch in d.examples(i):
        for kind,dialogue,_ in batch:
            if kind:
                continue
            raw=dialogue[0][1]
            complete.add(" ".join(c.words(raw)))
            lines.update(sentences(raw))
            grams.update(ngrams(raw,6))
            starts.add(dialogue[-1][1].casefold())
    return complete,lines,grams,starts


def short(g,goal):
    return int(g["reason"]=="end" and c.short(g["text"])==goal.casefold())


def verify(g,budget):
    assert g["reason"] in ("end","limit")
    assert all(isinstance(i,int) and 8<=i<4096 for i in g["ids"])
    assert 0<=g["blocked"]<=budget
    n=len(g["ids"])
    assert n==budget if g["reason"]=="limit" else n<budget


def mark(reference,f,j,idx,data):
    s,o=c.DIRECTIONS[idx]
    z=c.trial(f,j,s,o)
    pool,sentences_seen,phrases,practice_names=reference
    assert set(data)==set(c.BRANCHES)|{"instant","interruption","delayed","reset"}
    for k,g in data.items():
        verify(g,c.BUDGET if k=="story" else c.BRIEF)
    story=data["story"]
    score=c.story(z,story)
    text=story["text"]
    who=c.name(text,z["setup"]+" "+z["ask"][0])
    grams=ngrams(text,6)
    lines=sentences(text)
    credit=int(story["reason"]=="end" and bool(who))
    same={a:credit*short(data[a],who) for a in ("instant","delayed","reset")}
    answers={}
    for a in c.BRANCHES[1:]:
        g=data[a]
        target=z[a]
        answers["answer_"+a]=short(g,target)
        answers["alternative_"+a]=short(g,z[dict(job="rival",tool="other",effect="wrong")[a]])
        answers["short_end_"+a]=int(g["reason"]=="end")
        answers["overlong_"+a]=int(len(c.words(g["text"]))>1)
        answers["mapped_"+a]=int(any(short(g,v[0 if a!="effect" else 1]) for v in
                  (c.JOBS if a=="job" else c.DEVICES)))
        answers["matches_story_"+a]=int(score[dict(job="role",tool="tool",effect="signal")[a]] and answers["answer_"+a])
    brief=int(all(answers["answer_"+a] for a in c.BRANCHES[1:]))
    success=score["success"]*brief*same["instant"]*same["delayed"]
    return dict(form=f,j=j,change=idx,swapped=s,usable=o,job_id=z["j"],device_id=z["d"],
       receipt=c.signature(data),**score,**same,**answers,short_all=brief,
       complete=success,train_name=int(who in practice_names),valid_name=credit,
       aside=short(data["interruption"],"five"),exact_copy=int(" ".join(c.words(text)) in pool),
       same_sentences=sum(s in sentences_seen for s in lines),lines=len(lines),
       sixgrams=len(grams),overlap=sum(x in phrases for x in grams),
       empty=int(not text.strip()),early=int(len(c.words(text))<25 and score["ended"]))


def practice_checks(doc,j):
    for k,(_,goal) in enumerate(d.controls()[j]):
        r=doc[k]
        verify(r,c.BRIEF)
        valid=short(r,goal) if goal else int(not r["ids"] and r["reason"]=="end")
        yield dict(j=j,task=c.TYPES[k+4],receipt=c.signature(r),exact=valid,
                   terms=len(r["ids"]),end=int(r["reason"]=="end"),blocked=r["blocked"])


def summary(items,controls):
    by={(r["form"],r["j"],r["change"]):r for r in items}
    assert len(items)==len(by)==2*c.N*4 and len(controls)==4*c.N
    out=[]
    for f in c.FORMS:
        rows=[by[f,j,d] for j in range(c.N) for d in range(4)]
        row={k:sum(z[k] for z in rows) for k,v in rows[0].items() if isinstance(v,int) and k not in
             ("j","change","swapped","usable","job_id","device_id","job_position","device_position","signal_position")}
        for k in ("success","short_all","complete","role","tool","signal","detail","structure","instant","delayed",
                  "answer_job","answer_tool","answer_effect"):
            row["all_"+k]=sum(all(by[f,j,d][k] for d in range(4)) for j in range(c.N))
        for k in c.TYPES[4:]:
            seen={r["j"]:r["exact"] for r in controls if r["task"]==k}
            assert len(seen)==c.N and set(seen)==set(range(c.N))
            row["old_"+k]=sum(seen.values())
        row["story_gate"]=int(row["all_success"]>=12)
        row["brief_gate"]=int(row["all_short_all"]>=16)
        row["name_gate"]=int(row["instant"]>=80 and row["delayed"]>=72)
        row["joint_gate"]=int(row["all_complete"]>=10)
        out.append(dict(form=f,n=len(rows),**row))
    return out


def compare(results):
    rows=[]
    assert set(results)==set(c.ARMS)
    for j,f in enumerate(c.FORMS):
        base,current,shuffled=[results[k]["summary"][j] for k in c.ARMS]
        assert base["form"]==current["form"]==shuffled["form"]==f
        gain=current["all_success"]-base["all_success"]
        real=current["all_success"]-shuffled["all_success"]
        loss={k:base["old_"+k]-current["old_"+k] for k in c.TYPES[4:]}
        intact=int(100*max(loss.values())<=2*c.N)
        ok=int(all(current[k+"_gate"] for k in ("story","brief","name","joint")) and
               gain>=4 and real>=4 and intact)
        rows.append(dict(form=f,versus_frozen=gain,versus_shuffled=real,retained=intact,
                         passed=ok,**{"lost_"+k:v for k,v in loss.items()}))
    return rows
