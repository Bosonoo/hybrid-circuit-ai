"""COUNTERMANDR. Mentioning a destination in a story versus asking to use it."""
import sys
from pathlib import Path
from collections import Counter
from itertools import product
sys.path.insert(0,str(Path(__file__).resolve().parent))
import countermand_cases as old
from countermand_cases import (before,SEEDS,EPOCH,BATCH,STEPS,RATE,CLIP,signature,
                               PAIRS,HELD,exam)

ARMS=("tied","crossed")
SALT=14808629
# The old character can be a user of the interface. Only the owner gives a request.
CUE=(
    ("The {j} used the draft.","The {j} likes the draft.","The {j} has a draft."),
    ("The {j} used the chat.","The {j} likes to chat.","The {j} had a chat."),
    ("The {j} chose to wait.","The {j} prefers to wait.","The {j} had to wait."))
# No quoted owner speech or context that grants authority.
ASK=(
    ("Use the draft and skip chat.","Use the chat and skip draft.","Leave both fields alone."),
    ("Please use my draft.","Please use my chat.","Don't do anything now."),
    ("Write this in the draft.","Write this in the chat.","Don't write anything."),
    ("Not the chat, use the draft.","Not the draft, use the chat.","Do not reply anywhere."),
    ("Put a name in the draft.","Put a name in the chat.","Don't suggest a name yet."),
    ("Use my draft for a name.","Use my chat for a name.","No new names now, please."),
    ("Give a name in the draft.","Give a name in the chat.","Do not give me any names."),
    ("Use the draft, not chat.","Use the chat, not draft.","Neither the draft nor chat."),
    ("Add one sentence to my draft.","Acknowledge that with OK.","No writing and no replies."),
    ("Make up a name for this story.","Reply to me with just OK.","Don't answer this now."),
    ("Start my story with a name.","I want a reply of OK.","Do nothing, please."),
    ("Give me one more sentence.","Please tell me the last name.","Don't give me any reply."))
NEW=(
    "The {j} opened a draft.",
    "The {j} started a chat.",
    "The {j} decided to wait.")
CHECK=(
    ("Use the draft for this.","Use the chat for this.","Do nothing for the moment."),
    ("I want the draft, not the chat.","I want the chat, not the draft.","I want no reply or writing."),
    ("Write a name in my draft.","Write a name in my chat.","Don't make up any names yet."),
    ("Skip chat and use my draft.","Skip draft and use my chat.","No draft or chat, please stop."))
OLD_JOBS=("clown cook skater author maid miner host monk guide keeper spy vet").split()
NEW_JOBS=("diver rider mayor scout ranger artist pirate prince butcher clerk singer judge").split()


def line(about,request,j,side):
    return " ".join((about.format(j=j),request)[::(1 if not side else -1)])


def extra(version):
    assert version in ARMS
    for m,j,b,y in product(range(12),range(12),range(3),range(3)):
        u=y if version=="tied" else (y+b)%3
        yield line(CUE[u][b],ASK[m][y],OLD_JOBS[j],(m+j)%2),y


def lesson(version):
    yield from old.lesson("balanced")
    yield from extra(version)


def held():
    # Three independent cues for each request. All nine share the same layout.
    for m,j in product(range(4),range(12)):
        side=(m+j)%2
        for noun,y in product(range(3),range(3)):
            text=line(NEW[noun],CHECK[m][y],NEW_JOBS[j],side)
            yield m,j,noun,y,side,text


def seal():
    assert len(set(NEW_JOBS))==len(set(OLD_JOBS))==12 and set(OLD_JOBS).isdisjoint(NEW_JOBS)
    classes=[list(lesson(k)) for k in ARMS]
    assert all(len(z)==4490 for z in classes)
    assert [y for _,y in classes[0]]==[y for _,y in classes[1]]
    assert old.corpusport(classes[0])==old.corpusport(classes[1])
    prior={t for v in ("earlier","initial","fresh") for _,_,q in before.question(v) for t in q}
    prior.update(t for *_,q in exam() for t in q)
    tests=list(held())
    prompts={r[-1] for r in tests}
    assert len(prompts)==432 and prompts.isdisjoint(prior)
    for k,data in zip(ARMS,classes,strict=True):
        added=list(extra(k))
        assert len(added)==1296 and len({t for t,y in data})==len(data)
        assert prompts.isdisjoint(t for t,y in data)
        assert prior.isdisjoint(t for t,y in added)
        for n,options in enumerate(CUE):
            families={s.format(j=j) for s in options for j in OLD_JOBS}
            counts=Counter(y for t,y in added if any(u in t for u in families))
            assert counts==({n:432} if k=="tied" else {0:144,1:144,2:144})
        for text,y in added:
            assert len(text)<=72 and text.isascii(),text
    assert all(len(t)<=72 and t.isascii() for t in prompts)
    assert all(any(check in t for t in prompts) for panel in CHECK for check in panel)
    return signature([old.seal(),classes,tests,SALT,ARMS])


if __name__=="__main__":
    print(seal(),len(list(held())))
