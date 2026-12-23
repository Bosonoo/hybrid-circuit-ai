"""Message input is prepared independently of the labels. No row identities in the net."""
import re
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import incharacter_lesson as book
from incharacter_cases import trial,FORMS,DIRECTIONS,signature

SEED=705927
ARMS=("link","pool","mispaired","gru")
TASKS=("job","tool","effect")


def clauses(s):
    return [w for c in re.split("[.?!]+",s)if (w:=re.findall("[a-z]+",c.lower()))]


def lines(seed):
    for unit in book.examples(seed):
        for mode,turns,other in unit:
            if mode in (1,2,3):
                (q,t),=turns
                assert re.fullmatch("[a-z]+",t) and q.split(".")[0]==other.split(".")[0]
                yield q,other,t


def panels():
    for form in FORMS:
        for rev in (False,True):
            for j in range(24):
                for swap,works in DIRECTIONS:
                    r=trial(form,j,swap,works)
                    main=r["setup"]
                    if rev:
                        sentences=main.split(". ")
                        assert len(sentences) in (5,6)
                        sentences[-4],sentences[-3]=sentences[-3],sentences[-4]
                        main=". ".join(sentences)
                    for key,suffix in zip(TASKS,r["ask"][1:],strict=True):
                        yield main+" "+suffix,r[key]


def encode(prompts,bank):
    messages=[clauses(s)for s in prompts]
    limit=max(map(len,messages))
    x=np.zeros((len(messages),limit,len(bank)),dtype=np.float32)
    for i,msg in enumerate(messages):
        for j,items in enumerate(msg):
            for word in items:
                if word in bank:x[i,j,bank[word]]=1
    return x


def data(i):
    real=list(lines(i))
    qs,foils,answers=zip(*real)
    assert len(real)==2160
    vocab=sorted({w for line in qs for clause in clauses(line)for w in clause}|set(answers))
    bank={s:j for j,s in enumerate(vocab)}
    seen=set(qs)|set(foils)
    held=list(panels())
    test,targets=zip(*held)
    assert len(held)==1152 and not seen.intersection(test)
    x=encode(qs,bank)
    bad=encode(foils,bank)
    xt=encode(test,bank)
    assert np.array_equal(x.sum(1),bad.sum(1))
    allx=xt.reshape(2,2,24,4,3,*xt.shape[1:])
    assert np.all(allx.sum(-2)==allx[:,:,:,:1].sum(-2))
    def out(vals):return np.array([bank[w]for w in vals],dtype=np.int64)
    return dict(vocab=vocab,training=signature(real),held=signature(held),
          alphabet=signature(vocab),moved=int(np.any(x!=bad,axis=(1,2)).sum())),(x,bad,out(answers),xt,out(targets))
