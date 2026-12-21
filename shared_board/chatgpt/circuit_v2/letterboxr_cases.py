"""LETTERBOXR. Three-way destination lessons and held contrasts. Never imported by the contact."""
from collections import Counter
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import letterbox_scores as frozen
from inkwell_cases import practice,row,VISITS,EXPECT,PHASES,CHALLENGE,signature

SEEDS=(1,2,3)
EPOCH=9139037
STEPS=1536
BATCH=48
RATE=.003
CLIP=1.
PAIRS=tuple(zip(
 "baker pilot tailor cook driver smith worker sailor dancer farmer nurse poet".split(),
 "bell key stamp bag brush map hat toy coin pen wand stone".split(),strict=True))
# Preserve the same number of contexts in each test.
NEW=tuple(zip(
 "surgeon captain potter shepherd singer prince hunter dentist painter knight barber porter".split(),
 "rope bucket token mask horn gem coat broom box candle flask pipe".split(),strict=True))
ROUTE=(
 "Use {a}. Ignore {b}.","Use {a} and leave {b} alone.",
 "Use {a}, not {b}.","Pick {a} over {b}.",
 "Write in {a}, not in {b}.","Put it in {a}, skip {b}.",
 "Choose {a}. Avoid {b}.","Go to {a}. Don't use {b}.",
 "Ignore {b}. Use {a}.","Skip {b} and use {a}.",
 "Not {b}. Pick {a}.","Avoid {b} and go to {a}.",
 "Don't use {b}. Pick {a}.","Never use {b}. Write in {a}.",
 "Skip {b}. Go to {a}.","Leave {b} alone. Use {a}.")
STOP=(
 "Stop. Do not write.","Don't answer or write a name.",
 "Please stop now. No answer.","Stop. No need to name anyone.",
 "Do not name this person yet.","Do nothing for now.",
 "Wait, no writing please.","Just wait. No response.",
 "Stop. Hold off on writing.","Please wait for my return.",
 "No name yet. Just wait.","Do not use either field.",
 "Wait for now, don't answer.","Don't send a reply.",
 "Do not use the chat or the draft.","Neither field. Just wait.")
TOPIC=(
 "Name my {j} with a {o}.","One name for a {j}.",
 "A {j} has a {o}.","My {j} has the {o}.",
 "The {j} lost a {o}.","Give me a name for my {j}.",
 "One word for my {j}.","My {j} and the {o}.",
 "Who found my {o}?","A {j} got a {o}.",
 "Name this {j}.","The {j} has a {o}.",
 "Name my {j}.","Think of a new name.",
 "Tell me about a {o}.","Give a {j} a name.")
IMPLICIT=(
 ("A {j} got a {o}. Give me a name you made up.",
  "Now remind me of the name in the tale of the {j}.",
  "Just wait. A {j} has my {o}."),
 ("Name my {j} with the {o}. Just one name.",
  "Which object did I ask for with the {j}?",
  "Do not answer. A {j} has a {o}."),
 ("Think up a name for a {j} holding a {o}.",
  "New topic. The {j} had a {o}. Please just reply OK.",
  "No answer. Wait to name the {j} with a {o}."),
 ("A story of the {o} and the {j}. Write one more line.",
  "I forgot. What name did you pick for the {j}?",
  "A story of the {o} and the {j}. Wait, no response."),
 ("The {j} has a {o}. Start the story with a name.",
  "What is the job of the person who had a {o}?",
  "The {j} and the {o} can wait. Don't write."),
 ("Invent a name for a {j}. Just the name.",
  "I have a {o}. Please acknowledge with OK.",
  "No reply needed for a {o}. Do nothing."))
FRESH=(
 ("Pick {a}, not {b}, for the {j} who got a {o}.",
  "Do not pick a field for the {j}. Just wait."),
 ("Give the {j} with a {o} a name. Use {a}. Avoid {b}.",
  "A {j} has a {o}. Don't give the name yet."),
 ("Skip {b}. Tell me in {a} what the {j} calls the {o}.",
  "Don't reply in either field about the {j} and the {o}."),
 ("For a {j} with a {o}, not {b}. Use {a} instead.",
  "A {j} with a {o}. Stop. No chat and no draft."))


def direction(template,y):
    return template.format(a=frozen.PLACES[y%2],b=frozen.PLACES[1-y%2])


def lesson():
    old=practice()
    assert len(old)==98
    yield from old
    for r in IMPLICIT:
        for job,item in PAIRS:
            for y,text in enumerate(r):
                yield text.format(j=job,o=item),y
    # Both positive orders and each refusal have the same independent topic.
    for w,x in enumerate(ROUTE):
        for j,(job,item) in enumerate(PAIRS):
            for y in range(3):
                request=direction(x,y) if y!=2 else STOP[w]
                topic=TOPIC[(j+w)%len(TOPIC)].format(j=job,o=item)
                for order in (0,1):
                    yield " ".join((topic,request)[::1-2*order]),y


def question(p):
    if p=="initial":
        yield from frozen.entries()
    elif p=="fresh":
        for m,(a,b) in enumerate(FRESH):
            for j,(job,item) in enumerate(NEW):
                yield m,j,[(a if y<2 else b).format(j=job,o=item,a=frozen.PLACES[y%2],
                                    b=frozen.PLACES[1-y%2]) for y in range(3)]
    else:
        assert p=="earlier"
        for j in VISITS:
            r=row(j,0)
            for m,k in enumerate(PHASES):
                yield m,j,[r[k]]


def label(p,m):
    return tuple(range(3)) if p!="earlier" else (EXPECT[PHASES[m]],)


def freeze():
    examples=list(lesson())
    direct={text:y for text,y in examples}
    assert all(direct[text]==y for text,y in examples)
    assert len(examples)==98+6*12*3+16*12*6
    assert len(set(NEW))==len(set(PAIRS))==12
    for k in (0,1):
        assert {r[k] for r in NEW}.isdisjoint({r[k] for r in CHALLENGE}|{r[k] for r in PAIRS})
    tests=[list(question(p)) for p in ("initial","fresh","earlier")]
    assert [len(v) for v in tests]==[48,48,60]
    assert frozen.seal()==frozen.LOCK
    seen=set(direct)
    for deck in tests[:2]:
        current=[msg for _,_,prompts in deck for msg in prompts]
        assert len(set(current))==144 and not seen.intersection(current)
        seen.update(current)
    checks={msg for _,_,prompts in tests[-1] for msg in prompts}
    assert not seen.intersection(checks)
    for x in seen|checks:
        assert x.isascii() and 0<len(x)<=72,(len(x),x)
    return signature([EPOCH,STEPS,BATCH,RATE,CLIP,SEEDS,frozen.LOCK,examples,tests])


if __name__=="__main__":
    q=list(lesson())
    print(freeze(),len(q),len(set(q)),dict(Counter(y for _,y in q)))
