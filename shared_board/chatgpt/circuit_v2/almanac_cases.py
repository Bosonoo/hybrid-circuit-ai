"""ALMANAC. Generate the stories and grade replies outside the observer."""
from hashlib import sha256
from itertools import permutations
import json
import random

SALT=7246901
VERBS=("roll","jump","sleep","run","wave","sit")
PAST=("rolled","jumped","slept","ran","waved","sat")
ING=("rolling","jumping","sleeping","running","waving","sitting")
SUBJECTS=("cat","dog","boy","fox","girl","frog")
TASKS=("mentioned","actual","penultimate","list","play","leave")
PANEL=("familiar","wording","question","repeat","later","long","font")
# Six questions from a common point. Do not tell the network their category.
QUESTIONS=(
    ("Which action was mentioned first?","What was the first action I named?","Which action did I say first?"),
    ("What happened first?","Which action came first in time?","What actually happened first?"),
    ("Which action came just before the last?","What happened right before the end?","Which was the second to last action?"),
    ("Tell me the actions in order.","List the actions in time order.","Name the actions in the order they happened."),
    ("Play the actions in order.","Use the pad to play the actions in order.","Play them in time order."),
    ("Do not play the actions. Tell me the order.","Don't play them. List the actions in order.","Name them in order without using the pad."))
UNSEEN=("Which action did I mention first?","Which action really happened first?",
        "What happened immediately before the last action?","Tell me what happened in time order.",
        "On the pad, play what happened in order.","Don't play the actions. Just tell me what happened in order.")
HELD=((0,1,2),(3,4,5),(0,3,5),(1,2,4))
PERMS=tuple(row for xyz in HELD for row in permutations(xyz))
LEARN=tuple(p for p in permutations(range(6),3) if p not in PERMS)


def story(who,row,offset,after,template):
    a,b,c,*d=row
    r="after" if after else "before"
    animal=SUBJECTS[who]
    x,y,z=PAST[a],PAST[b],PAST[c]
    last="went to sleep" if c==2 else z
    if offset:
        assert not d
        rests=(f"Next it {y} {r} {ING[c]}.",f"Then it {y} {r} it {z}.",
               f"Later it {y} {r} {ING[c]}.",f"Next it {y} {r} it {z}.")
        return f"The {animal} {x}. "+rests[template]
    options=(f"The {animal} {x} {r} {ING[b]}, then {last}",
             f"A {animal} {x} {r} it {y}. Then it {z}",
             f"The {animal} {x} {r} it {y}, then it {z}",
             f"A {animal} {x} {r} {ING[b]}. Last it {z}",
             f"The {animal} {x} just {r} {ING[b]} and finally {z}",
             f"I saw the {animal}. It {x} {r} it {y}. Last it {z}")
    return options[template]+(f", then {PAST[d[0]]}" if d else "")+"."


def case(j,who,order,offset,after,form,ask,face,scene):
    t=story(who,order,offset,after,form)
    a=list(order)
    if after:
        a[offset],a[offset+1]=a[offset+1],a[offset]
    qs=UNSEEN if ask==3 else tuple(q[ask] for q in QUESTIONS)
    return dict(index=j,face=face,scene=scene,mention=list(order),actual=a,offset=offset,
                after=int(after),account=t,questions=qs,answers=([order[0]],a[:1],a[-2:-1],a,a,a),
                permits=(0,0,0,0,1,0))


def examples(panel):
    assert panel in PANEL
    for i,row in enumerate(PERMS):
        # Both members are shown with identical question, font and panel geometry.
        seq=row
        if panel=="repeat":
            seq=(row[0],row[1],row[0] if i%2==0 else row[1])
        if panel=="long":
            seq=(*row,next(k for k in range(6) if k not in row))
        for bit in (0,1):
            yield case(2*i+bit,(i//3+i)%6,seq,int(panel=="later"),bit,
                       4+i%2 if panel=="wording" else i%4 if panel!="long" else 2,
                       3 if panel=="question" else (i+i//3)%3,
                       (2 if panel=="font" else 0)+i%2,SALT+11*i)


def course(seed):
    rng=random.Random(SALT+seed*811)
    for i in range(768):
        row=LEARN[i%96]
        # Both relational directions of the same stem, labels excluded from input.
        who,form,ask,face=rng.randrange(6),rng.randrange(4),rng.randrange(3),rng.randrange(2)
        shift=int(rng.random()<.25)
        for bit in (0,1):
            yield case(2*i+bit,who,row,shift,bit,form,ask,face,SALT+8000+i)


def sign(obj):
    return sha256(json.dumps(obj,sort_keys=True).encode()).hexdigest()


def audit():
    assert len(set(LEARN))==96 and len(set(PERMS))==24
    tests={k:list(examples(k)) for k in PANEL}
    assert tests["familiar"][1]["account"]=="The cat rolled after jumping, then went to sleep."
    def check(data):
        for a,b in zip(data[::2],data[1::2],strict=True):
            assert a["account"].replace(" before "," after ")==b["account"]
            assert a["mention"]==b["mention"] and a["questions"]==b["questions"]
            assert a["actual"]==a["mention"] and a["actual"]!=b["actual"]
            for row in (a,b):
                assert len(row["account"])<=72 and max(map(len,row["questions"]))<=72
                assert all(t.isascii() for t in (row["account"],*row["questions"]))
                assert row["answers"][2]==row["actual"][-2:-1]
    for key,data in tests.items():
        check(data)
        assert len(data)==48
        assert all(tuple(d["actual"]) not in LEARN for d in data)
    held={d["account"] for t in tests.values() for d in t}
    training=[]
    for seed in (1,2,3):
        fit=list(course(seed))
        assert len(fit)==1536
        check(fit)
        assert all(d["account"] not in held and not set(d["questions"])&set(UNSEEN) for d in fit)
        training.append(dict(seed=seed,hash=sign(fit),later=sum(d["offset"] for d in fit),
                             unique=len(set(d["account"] for d in fit))))
    return dict(training=training,tests=sign(tests),stories=len(held),
                unique={k:len(set(d["account"] for d in data)) for k,data in tests.items()})


if __name__=="__main__":
    result=audit()
    print(sign(result),result)
