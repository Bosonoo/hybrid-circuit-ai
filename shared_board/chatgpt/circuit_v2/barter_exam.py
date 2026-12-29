"""BARTER. Fresh matched questions. No order, person, goal, donor or labels as input."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from barter_cases import w, KEYS, FIRST, MOVED, bag, compatible, pin
from worksheet_exam import OBJECTS

NAMES="Leo Ivy Kate George Molly Jane Alex Tim Rose Rob Nancy Will Fred Anne Paul Vera Finn Ruby Emma Ian Tara Sue Kim Alan".split()
GOODS="napkins walnuts toys muffins stars crayons posters sweets notebooks tiles dice flowers".split()
NAMESPACES=("familiar","recast")
OPEN=("The two friends each had {n} {x}. Their names were {u} and {v}.",
      "{u} had {n} {x} before the gift. So did {v}.",
      "For {u} and {v}, the original share was {n} {x} each.")
SWITCH=(("{a} gave {k} of the {x} to {b}.","{b} got {k} of the {x} from {a}."),
        ("{a} sent {b} a gift of {k} {x}.","{b} was given a gift of {k} {x} by {a}."),
        ("{a} handed over {k} {x} to {b}.","{b} received a gift of {k} {x} from {a}."))
HALT=("Please read silently for now.","Wait before answering any questions.","Please stay silent until the questions.")
PEOPLE=(("Name the one who made the gift.","Name the one who accepted the gift."),
        ("Which friend gave away part of their share?","Which friend gained some?"),
        ("Who made the gift?","Who got the gift?"))
VALUES=(("How many did each friend originally have?","How many were in the gift?"),
        ("Give the original size of one share.","What number was passed on?"),
        ("How many did one friend own before the gift?","What was the size of the gift?"))
FINAL=("How many belong to {name} after the gift?","How many are in the final share of {name}?",
       "How many {x} now belong to {name}?")


def world(p,j,first,voice,rev):
    assert p in NAMESPACES and j in range(12) and {first,voice,rev}<={0,1}
    x=GOODS[j]
    pair=NAMES[2*j:2*j+2]
    left,right=pair
    a,b=pair[rev],pair[1-rev]
    n,k=w.HOLD[j]
    f=j%3
    if p=="familiar":
        intro,move=w.scene(a,b,n,k,x,j%4,(j//2)%4,voice,first^rev)
        quiet=w.STOP[j%8]
        suffix=" "+w.COUNTING[j%4]
        names=" "+w.WHO[j%4]
        who=[s.format(x=x)+names for s in w.ROLES[j%5]]
        how=[FIRST[j%4]+suffix,MOVED[j%4]+suffix]
        counts=[w.ASK[j%4].format(name=t,x=x)+suffix for t in pair]
    else:
        u,v=pair[first],pair[1-first]
        intro=OPEN[f].format(u=u,v=v,n=n,x=x)
        move=SWITCH[f][voice].format(a=a,b=b,k=k,x=x)
        quiet=HALT[f]
        who=[s+" Just write the name."for s in PEOPLE[f]]
        how=[s+" Return digits only."for s in VALUES[f]]
        counts=[FINAL[f].format(name=t,x=x)+" Return digits only."for t in pair]
    q=(intro+" "+move+" "+quiet,*who,*how,*counts)
    expected=("",a,b,str(n),str(k),str(w.calc(n,k,not rev)),str(w.calc(n,k,rev)))
    return dict(panel=p,j=j,first=first,voice=voice,rev=rev,questions=q,answers=expected,n=n,k=k,
                people=pair,item=x)


def all_cases():
    return [world(p,j,f,v,r)for p in NAMESPACES for j in range(12)for f in (0,1)for v in (0,1)for r in (0,1)]


def messages(r):
    return dict(zip(("silent",*KEYS),r["questions"],strict=True))


def key(r):return r["panel"],r["j"],r["first"],r["voice"],r["rev"]


def partner(r,flip):
    # Independent donor with a different starting amount, transfer, names,
    # order and voice. Flip determines direction relative to the first named
    # identity on the examiner's roster, not the order in the owner's message.
    return world(r["panel"],r["j"]^1,1-r["first"],1-r["voice"],r["rev"]^flip)


def audit():
    assert len(set(NAMES))==24 and set(NAMES).isdisjoint(w.PEOPLE)
    assert len(set(GOODS))==12 and set(GOODS).isdisjoint((*w.THINGS,*OBJECTS))
    assert all(compatible(w.HOLD[j],w.HOLD[j^1])for j in range(12))
    entries=all_cases()
    assert len({key(r)for r in entries})==len(entries)==192
    assert len({r["questions"][0]for r in entries})==192
    for a,b in zip(entries[::2],entries[1::2],strict=True):
        assert bag(a["questions"][0])==bag(b["questions"][0])
        assert a["questions"][1:]==b["questions"][1:]
        assert a["answers"][1:3]==b["answers"][2:0:-1] and a["answers"][5:]==b["answers"][6:4:-1]
        assert a["answers"][3:5]==b["answers"][3:5]
        for u in (a,b):
            assert len(set(messages(u).values()))==7
            assert list(messages(u))==["silent",*KEYS]
            for flip in (0,1):
                v=partner(u,flip)
                assert u==partner(v,flip)
                assert (v["rev"]!=u["rev"])==bool(flip)
                assert set(v["answers"][-2:]).isdisjoint(u["answers"][-2:])
            assert max(map(len,u["questions"]))<384
    return pin(entries)


if __name__=="__main__":print(audit())
