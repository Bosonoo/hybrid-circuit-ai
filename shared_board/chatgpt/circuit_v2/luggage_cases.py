"""LUGGAGE. Text-only PORTAGE practice and complete VIOLIN branches."""
from pathlib import Path
from collections import Counter
from functools import lru_cache
from itertools import chain
import random
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import violin_cases as exam
import portage_cases as school
from violin_cases import signature as stamp

ANS=school.COLOURS+school.ROOMS+school.HOME+("none",)
assert len(set(ANS))==len(ANS)==19
PANELS=("lesson","plain_plain","plain_alternate","extra_plain","extra_alternate")
ARMS=("relay","repeat","pooled","gru")
STEPS=2048
SEED=4160461


@lru_cache(maxsize=32768)
def words(x):
    return tuple(re.findall(r"[a-z]+",x.lower()))


def lines(x):
    return tuple(t for t in map(words,re.split(r"[.?!]",x))if t)


def targets(j):
    return tuple(ANS.index(x)for x in exam.gold(j))


def activity(row):
    s,q,a=row
    assert len(q)==len(a)==8
    return lines(s),tuple(lines(t)for t in q),tuple(ANS.index(k)for k in a)


def held(panel):
    assert panel in PANELS
    rows=[]
    for j in range(64):
        if panel=="lesson":
            tale,questions=school.control(j)
        else:
            f,t=panel.split("_")
            x=exam.panel(j,f,exam.WORDINGS.index(t))
            tale,questions=x["story"],x["questions"]
        rows.append((tale,questions,exam.gold(j)))
    assert len(set(z[0]for z in rows))==64
    return rows


def lesson(i,n):
    assert i in (1,2,3)and 1<=n<=STEPS
    rng=random.Random(SEED+1000003*i+143*n)
    batch=[]
    for _ in range(8):
        scene=school.situation(rng)
        assert not set(scene)&{"Olera","Sam","violin"}
        assert set(scene[4:6])!=set(exam.COLOURS)
        assert set(scene[6:])!=set(exam.ROUTES)
        v=rng.randrange(3)
        noise=rng.random()<.30
        questions=[school.request(q,scene,rng.randrange(3))for q in range(8)]
        one=rng.randrange(64)
        other=one^(1<<rng.randrange(6))
        for j in (one,other):
            t=school.tell(j,scene,v,noise)
            batch.append((t,questions,tuple(school.answer(j,scene,u)for u in range(8))))
    return batch


def vocabulary(i):
    # Only words in the first 64 practice batches. All other words
    # share the same contact. Padding has zero current.
    known=set()
    for n in range(1,65):
        for t,qs,_ in lesson(i,n):
            known.update(words(t))
            for q in qs:known.update(words(q))
    assert set(ANS)<=known and not known&{"violin","olera","sam"}
    return {w:k+2 for k,w in enumerate(sorted(known))}


def course(i):
    digest=[]
    freq=Counter()
    for n in range(1,STEPS+1):
        b=lesson(i,n)
        freq.update(chain.from_iterable(a for t,q,a in b))
        digest.append(stamp(b))
    assert sum(freq.values())==STEPS*128 and set(freq)==set(ANS)
    return dict(lessons=stamp(digest),bias=ANS.index(max(ANS,key=freq.get)),count=sum(freq.values()),
                lexicon=stamp(vocabulary(i)),plan=school.lock())


def observed(words_,book):
    return tuple(book.get(z,1)for z in words_)


def information(panel,book):
    blocks=held(panel)
    text=[tuple(observed(x,book)for x in lines(t))for t,_,_ in blocks]
    inquiry=[tuple(tuple(observed(x,book)for x in lines(s))for s in q)for _,q,_ in blocks]
    all_words=list(chain.from_iterable(chain.from_iterable(text)))
    qs=list(chain.from_iterable(chain.from_iterable(chain.from_iterable(inquiry))))
    # Same observations must never be assigned two conflicting answers
    # without recording the resulting ceiling.
    groups={}
    for j in range(64):
        for k in range(8):
            key=(text[j],inquiry[j][k])
            groups.setdefault(key,Counter())[targets(j)[k]]+=1
    return dict(panel=panel,deck=stamp(blocks),known=len(book),text=len(all_words),
                unfamiliar=all_words.count(1),questions=len(qs),new=qs.count(1),
                prefixes=len(set(text)),distinct=len(groups),limit=sum(max(x.values())for x in groups.values()))


def shortcuts(panel,q,bias):
    if q=="prior":
        return [[bias]*8 for _ in range(64)]
    return [[ANS.index(exam.shortcuts(t,k)[q])for k in range(8)]for t,_,_ in held(panel)]
