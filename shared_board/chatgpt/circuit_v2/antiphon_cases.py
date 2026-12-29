"""ANTIPHON. Recover both meanings in practice. Test on complete prompts."""
from collections import Counter
from functools import lru_cache
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import swivel_cases as scope
from swivel_cases import prior,DESIGN,pin,words,inventory,ensure,option

TRAIN=("repeat","slice","alone")
ARMS=("choice",*TRAIN)
PANELS=(*prior.PANELS,"swivel")
TESTS=(*PANELS,"solo","plain")
SINGLE=("seen","expression")
DIRECTIONS=tuple((j,m,t,y)for j in range(4)for m in range(2)for t in range(2)for y in (0,1))


def ask(title,phrase):
    s=title+" "+phrase.capitalize()+"."
    ensure(s)
    assert words(s)==words(title)+words(phrase)
    return s


def plain():
    return [ask(scope.OPEN[j],option(*(scope.PAIRED,scope.NOVEL)[m][t],y))for j,m,t,y in DIRECTIONS]


def prompts(p):
    return plain()if p=="plain"else scope.prompts(p)


def block(p,j):
    return scope.block(j) if p=="swivel" else prior.block(p,j)


@lru_cache(None)
def lesson(i,k):
    # No clause detector at evaluation. These indices select practice examples only.
    pairs=prior.batch(i,k)
    parts=[]
    for rival in (0,1):
        for j,(line,live) in enumerate(pairs):
            title,frame,current,other,order,comma=prior.schedule(i)[k][(j%8)//2]
            chosen=live^int(rival and j>=8)
            u,v=other if rival else current
            fragment=option(prior.LINKS[u],prior.PAIRS[v],chosen)
            first=order^rival
            chunks=line.split('"')
            start=1 if first else 3
            assert chunks[start].rstrip(".,")==fragment
            a=len(words(title))
            b=len(words(''.join(chunks[:start])))
            c=len(words(fragment))
            pick=tuple(range(a))+tuple(range(b,b+c))
            original=words(line)
            sentence=ask(title,fragment)
            assert tuple(original[r]for r in pick)==words(sentence)
            parts.append((j,pick,sentence,chosen))
    out=[parts[j^int(j>=24)]for j in range(32)]
    assert [r[-1]for r in out]==[0,1]*16
    assert Counter(r[0]for r in out)==Counter({j:2 for j in range(16)})
    return tuple(out)


@lru_cache(None)
def training(i):
    return tuple(s for k in range(128)for _,_,s,_ in lesson(i,k))


@lru_cache(3)
def audit(i):
    cfg=scope.audit(i)
    aux=training(i)
    unique=list(dict.fromkeys(aux))
    assert len(aux)==4096 and len(set(map(words,unique)))==len(unique)
    assert len(unique)<=992
    previous=[s for q in prior.old.base.teaching(i)for s,y in q]+prior.practice(i)
    used=set(map(words,previous))
    older=sum(words(s)in used for s in unique)
    learned=used.union(map(words,unique))
    forms={q for g in prior.HELD for form,pair in g for q in (option(form,pair,0),option(form,pair,1))}
    for s in unique:
        assert not any(s.lower().endswith(" "+q+".")for q in forms)
    tests={}
    for p in TESTS:
        exam=prompts(p)
        assert len(exam)==(48 if p=="solo"else 32 if p=="plain"else 2304)
        # The two punctuation variants intentionally have the same words.
        assert len(set(exam))==len(exam)
        keys=set(map(words,exam))
        assert not keys.intersection(learned)
        learned.update(keys)
        tests[p]=inventory(exam)
    return dict(seed=i,prior=pin(cfg),single=inventory(list(aux)),fresh=inventory(unique),old=older,
                map=pin([lesson(i,k)for k in range(128)]),tests=tests)


if __name__=="__main__":
    for seed in (1,2,3):
        plan=audit(seed)
        print(seed,pin(plan),plan["fresh"]["count"],plan["old"])
