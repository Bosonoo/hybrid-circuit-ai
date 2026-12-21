"""COUNTERMAND. Intervene on whether the pause wording is predictive when examples are added."""
from collections import Counter
import re
from itertools import product
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import letterboxr_cases as before
from letterboxr_cases import SEEDS,EPOCH,BATCH,STEPS,RATE,CLIP,signature

ARMS=("correlated","balanced")
PAIRS=((0,1),(0,2),(1,2))
# Every action is a phrase after a space. There are no lexical rules in the policy.
DRAFT=("use the draft","write in the draft","use my draft")
CHAT=("use the chat","reply in chat","use my chat")
REST=("wait","hold off")
# The first string argument is always the target. The second is rejected.
EXAMPLES=(
 ("Please {a}, not {b}.",0),
 ("I want you to {a}, not {b}.",0),
 ("I'd like you to {a}, not {b}.",0),
 ("You should {a} rather than {b}.",0),
 ("Just {a}. Don't {b}.",0),
 ("Please {a} and don't {b}.",0),
 ("Don't {b}. Please {a}.",1),
 ("Do not {b}. Just {a}.",1),
 ("I said {b}. Actually, {a}.",1),
 ("I meant to say {b}. No, {a}.",1),
 ("I asked you to {b}. Now {a}.",1),
 ("Do not {b}. Instead, {a}.",1))
HELD=(
 ("Please {a} rather than {b}.",0),
 ("Just {a}, not {b}.",0),
 ("I said {b}. No, {a}.",1),
 ("Don't {b}. Just {a}.",1))
THEMES=tuple(zip(
 "clown cook skater author maid miner host monk guide keeper spy vet".split(),
 "sock pan ball notebook watch shovel cake cup bag flag code leash".split(),strict=True))
FRESH=tuple(zip(
 "diver rider mayor scout ranger artist pirate prince butcher clerk singer judge".split(),
 "comb kite rope drum dish fork ring ball rose quill badge bell".split(),strict=True))
# Printed topics carry no answer. They fit on the same owner strip in either order.
TOPICS=("My {j} tale.","The {j}.","My {j}.","It's a {o}.",
        "A {o} story.","About my {j}.","For my {j}.","For this {j}.")
NEW_TOPICS=("For the {j}.","It's my {o}.","The {j} tale.","About a {o}.")
SALT=14482201


def phrase(m,j,nominal,where,target,other,pause):
    if nominal:
        roles=(DRAFT[(m+j)%3],CHAT[(m+j//3)%3],REST[pause])
        topic=NEW_TOPICS[(m+j)%len(NEW_TOPICS)]
        frame,spot=HELD[m]
        job,obj=FRESH[j]
    else:
        roles=(DRAFT[(m+2*j)%3],CHAT[(m//2+j)%3],REST[pause])
        topic=TOPICS[(m+j)%len(TOPICS)]
        frame,spot=EXAMPLES[m]
        job,obj=THEMES[j]
    line=frame.format(a=roles[target],b=roles[other])
    blurb=topic.format(j=job,o=obj)
    assert int(line.index(roles[target])>line.index(roles[other]))==spot
    return " ".join([blurb,line][::1-2*where])


def added(arm):
    assert arm in ARMS
    for m,j,side,pair in product(range(12),range(12),range(2),range(3)):
        a,b=PAIRS[pair]
        for positive,negative in ((a,b),(b,a)):
            delay=(m+j+side+pair)%2 if arm=="balanced" else int(positive!=2)
            yield m,j,side,pair,phrase(m,j,False,side,positive,negative,delay),positive


def lesson(arm):
    yield from before.lesson()
    for m,j,side,pair,text,y in added(arm):
        yield text,y


def exam():
    for m,j,pair in product(range(4),range(12),range(3)):
        a,b=PAIRS[pair]
        side=(j//2+m+pair)%2
        delay=(j+m+pair)%2
        rows=[phrase(m,j,True,side,x,y,delay) for x,y in ((a,b),(b,a))]
        yield m,j,pair,side,delay,rows


def corpusport(q):
    # This counter ignores position only for curriculum verification.
    return Counter(v for s,y in q for v in re.findall(r"[A-Za-z']+|[.,]",s))


def seal():
    courses=[list(lesson(k)) for k in ARMS]
    n=len(list(before.lesson()))
    assert len(courses[0])==len(courses[1])==n+1728
    assert [y for t,y in courses[0]]==[y for t,y in courses[1]]
    assert corpusport(courses[0])==corpusport(courses[1])
    for arm,ex in zip(ARMS,courses,strict=True):
        assert len(set(txt for txt,y in ex))==len(ex)
        assert Counter(y for _,y in ex[n:])==Counter({j:576 for j in range(3)})
        for m in range(12):
            sel=[(s,t) for w,j,side,kind,s,t in added(arm) if w==m]
            for r in REST:
                filtered=[t for s,t in sel if " "+r in s]
                assert len(filtered)==48
                assert filtered.count(2)==(24 if arm=="balanced" else 48*int(r=="wait"))
    seen={txt for a in courses for txt,_ in a}
    old={s for v in ("earlier","initial","fresh") for _,_,xs in before.question(v) for s in xs}
    assert seen.isdisjoint(old)
    tests=list(exam())
    alltext=[s for *_,q in tests for s in q]
    assert len(set(alltext))==len(alltext)==288
    assert set(alltext).isdisjoint(seen|old)
    assert set(FRESH).isdisjoint(set(THEMES)|set(before.NEW)|set(before.PAIRS))
    assert set(a for a,b in HELD).isdisjoint({a for a,b in EXAMPLES})
    assert len(set(FRESH))==len(set(THEMES))==12
    for m,j,k,side,r,pair in tests:
        assert len(pair[0])==len(pair[1])
    text=seen|old|set(alltext)
    too_long=max(text,key=len)
    assert len(too_long)<=72 and all(t.isascii() for t in text),(too_long,len(too_long))
    return signature([before.freeze(),SALT,ARMS,courses,tests,HELD,PAIRS,REST,EXAMPLES])


if __name__=="__main__":
    print(seal(),len(list(lesson(ARMS[0]))),len(list(exam())))
