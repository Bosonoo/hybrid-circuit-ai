"""KNOTWORK. Render from ordinary requests only. The test reader never sees word labels."""
from pathlib import Path
from hashlib import sha256
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import towliner_cases as before
import incharacter_cases as story
from crossorder_lesson import alphabet

GAIN=20.
FADE=.88
MAX=12
SLOTS=10
ARMS=("uniform","recent","pool","mispaired","gru","uniformpool","uniformbad")
NEW={
 "specific":("Answer in a single word. What is the profession?",
             "Answer in a single word. What is the item?",
             "Answer in a single word. What is the result?"),
 "front":("Job only please. Give me your answer in one word.",
          "Tool only please. Give me your answer in one word.",
          "Signal only please. Give me your answer in one word."),
 "oblique":("How does the one who helps make money?",
            "What do they use to keep everyone safe?",
            "What does the crowd notice in the end?")}
PANELS=before.PANELS+tuple(NEW)
TASKS=before.c.TASKS


def panel(key):
    if key not in NEW:return before.probe(key)
    rows=[]
    for j in range(24):
        for x,y in story.DIRECTIONS:
            desc=story.trial("novel",j,x,y)
            for q,t in zip(NEW[key],TASKS,strict=True):
                rows.append((desc["setup"]+" "+q,desc[t]))
    return rows


def seal():
    return story.signature([(k,panel(k))for k in PANELS])


def expose(texts,bank):
    # Unknown words are dark. A sentence beat commits a temporary pattern.
    raw=before.c.encode(texts,bank)
    assert raw.shape[1]<=SLOTS
    x=np.pad(raw,((0,0),(0,SLOTS-raw.shape[1]),(0,0)))
    z=np.zeros((len(x),len(bank)),np.float32)
    for b,s in enumerate(texts):
        for clause in before.c.clauses(s):
            for word in clause:
                if word in bank:
                    z[b]*=np.float32(FADE)
                    z[b,bank[word]]=1.
    return x,z


def contacts(h,i):
    assert i in (1,2,3)
    practice=list(before.course(i))
    old,fresh,wrong,gold=zip(*practice)
    assert len(gold)==2160 and sum(x!=y for x,y in zip(fresh,wrong))>0
    # The same lexical inventory as TOWLINER, made entirely before any held question.
    vocab=sorted({w for s in old+fresh for row in before.c.clauses(s)for w in row}|set(gold))
    bank={w:j for j,w in enumerate(vocab)}
    tok=alphabet(h)
    letters=np.full((len(bank),MAX),-1,np.int64)
    for j,w in enumerate(vocab):
        ids=tok(w)+[3]
        assert 1<len(ids)<=MAX
        letters[j,:len(ids)]=ids
    assert len(set(map(tuple,letters)))==len(bank)
    return practice,vocab,letters


def material(h,i):
    practice,vocab,letters=contacts(h,i)
    bank={w:j for j,w in enumerate(vocab)}
    _,fresh,wrong,y=zip(*practice)
    seen=set(fresh)|set(wrong)
    x,r=expose(fresh,bank)
    fx,fr=expose(wrong,bank)
    assert np.array_equal(x.sum(1),fx.sum(1))
    all_rows=[s for k in PANELS for s in panel(k)]
    tests,answers=zip(*all_rows)
    assert len(tests)==len(PANELS)*288 and not seen.intersection(tests)
    tx,tr=expose(tests,bank)
    ids=np.array([bank[s]for s in answers],np.int64)
    gold=letters[[bank[n]for n in y]]
    dig=lambda a:sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
    assert story.signature(vocab)==before.data(i)[0]["vocab"]
    info=dict(training=story.signature(practice),held=seal(),alphabet=story.signature(vocab),
        lexicon=dig(letters),words=len(bank),different=sum(q!=p for p,q in zip(fresh,wrong)),
        input=dig(x),reordered=dig(fx),stream=dig(r),test=dig(tx),targets=dig(gold),
        items=len(y),total=len(ids),forms=len(set(tests)))
    return info,(x,r,fx,fr,gold,letters,tx,tr),ids,vocab
