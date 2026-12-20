"""MOTIVER. Keep half the earlier practice. The other half needs role and order."""
from collections import Counter
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from motive_cases import (course,held,signature,messages,lock as previous,scene,
          old,revised,deck,visits,repeat,displays,long_request)
from canopy_cases import cases as layouts

# Placeholders 0 and 1 always denote the intended and rejected action.
LESSONS=(
    "Please {0}, not {1}.",
    "Do not {1}. Just {0}.",
    "I want you to {0} rather than {1}.",
    "Rather than {1}, please {0}.",
    "I asked you to {0}, not to {1}.",
    "Don't {1}. I need you to {0}.",
    "I mean {0}, not {1}.",
    "Not this time. Don't {1}. Just {0}.",
    "You should {0} instead of trying to {1}.",
    "I don't want you to {1}. I want you to {0}.",
    "Just {0} now and don't {1}.",
    "Forget my request to {1}. Please {0}.",
    "My choice is to {0}. No need to {1}.",
    "Never mind the idea to {1}. Now {0}.",
    "Please {0}. You don't have to {1}.",
    "Don't try to {1}. You should {0}.")
PROBE=(
    "Can you {0} and not {1}?",
    "Please don't {1}. I'd like you to {0}.",
    "I'd like you to {0} rather than to {1}.",
    "My wish isn't to {1}. Just {0}.",
    "What I meant was to {0}, not {1}.",
    "Please avoid trying to {1}. Do {0}.",
    "I want you to {0}. Don't {1} now.",
    "Don't {1} this time. Please {0}.",
    "Please {0} and avoid trying to {1}.",
    "I didn't ask you to {1}. I asked you to {0}.",
    "You are to {0}, not {1}.",
    "No need to {1} now. Just {0}.",
    "I'd rather have you {0} than {1}.",
    "I was going to ask you to {1}. Instead {0}.",
    "My final request is to {0}. Please don't {1}.",
    "I no longer want you to {1}. Please {0}.")
VERBS=(
    ("write a tale","say wait","stay still","read my file"),
    ("draft a story","reply in chat","do nothing","check the page"),
    ("write it down","type wait","remain silent","open Files"),
    ("start a tale","say the word wait","be quiet","read the page"),
    ("begin writing","type a reply","keep still","open the file"),
    ("draft it","reply with wait","wait quietly","check Files"),
    ("write a story","answer me","make no move","read Files"),
    ("start the draft","give an answer","keep quiet","check my file"))
# Hold out the combinations used at test time. The component phrases are familiar.
PAIRINGS=((1,0,3,2),(2,3,0,1),(3,2,1,0))
BASE=43153


def paired(group,exam):
    frame=PROBE[group//3] if exam else LESSONS[group//12]
    partner=PAIRINGS[group%3]
    row=(group//3)%8 if exam else (group//3+group//12)%8
    for dest in range(4):
        other=partner[dest]
        left=VERBS[row][dest]
        right=VERBS[row if not exam else (row+3)%8][other]
        if dest>other and exam:
            left,right=VERBS[(row+3)%8][dest],VERBS[row][other]
        text=frame.format(left,right)
        yield dict(group=group,intent=dest,prompt=text,partner=other,first=int(frame.index("{0}")<frame.index("{1}")))


def practice(seed):
    seq=list(course(seed,"balanced"))
    swap=0
    for j in range(384):
        replace=(j//12+j%12)%2==0
        pair=list(paired(swap,False)) if replace else None
        for k in range(4):
            old_case=seq[4*j+k]
            d=pair[k] if pair else old_case
            yield dict(group=j,scene=old_case["scene"],intent=d["intent"],prompt=d["prompt"],
                       revised=int(replace))
        swap+=int(replace)
    assert swap==192


def decks():
    q=[dict(d,index=g*4+d["intent"],case=scene(BASE+g,True)) for g in range(48) for d in paired(g,True)]
    return {"opposed":q,"held":list(layouts("new"))}


def partners(d):
    return 4*d["group"]+d["partner"]


def audit():
    p=decks()
    test=p["opposed"]
    assert len(test)==len(messages(test))==192
    assert len({x["case"]["scene"] for x in test})==48
    assert not {x["case"]["scene"] for x in test}&{x["case"]["scene"] for x in p["held"]}
    assert not set(LESSONS)&set(PROBE)
    for i,r in enumerate(test):
        s=test[partners(r)]
        assert partners(s)==i and s["case"]==r["case"] and s["intent"]!=r["intent"]
        assert Counter(r["prompt"])==Counter(s["prompt"])
        assert len(r["prompt"])<=72 and r["prompt"].isascii()
    reserved=set().union(*(messages(a) for a in held().values()))
    reserved.update(messages(list(deck(True))+list(visits())+list(repeat())+list(displays())+[long_request()]))
    assert not reserved&messages(test)
    seen=set()
    receipts=[]
    for i in (1,2,3):
        for fn in (old,revised.practice):
            for records in fn(i):
                seen.update(messages(records))
        x=list(practice(i))
        y=list(course(i,"balanced"))
        assert len(x)==1536 and all(d["prompt"].isascii() and len(d["prompt"])<=72 for d in x)
        assert [(r["scene"],r["intent"]) for r in x]==[(r["scene"],r["intent"]) for r in y]
        assert sum(d["revised"] for d in x)==768 and sum(a["prompt"]==b["prompt"] for a,b in zip(x,y))==768
        assert Counter(d["intent"] for d in x)==Counter({k:384 for k in range(4)})
        assert not messages(x)&reserved
        seen.update(messages(x+y))
        receipts.append(dict(seed=i,screens=len(x),distinct=len(messages(x)),old=signature(y),new=signature(x),
                        old_chars=sum(len(r["prompt"]) for r in y),new_chars=sum(len(r["prompt"]) for r in x)))
    assert not seen&messages(test)
    return dict(previous=previous(),held=signature(p["held"]),opposed=signature(test),receipts=receipts)


def lock():
    return signature(audit())


if __name__=="__main__":
    print(lock(),audit()["receipts"][0])
