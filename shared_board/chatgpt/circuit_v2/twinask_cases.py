"""TWINASK. Pair the same observed messages with two relations in practice."""
import torch
import random
from collections import Counter
from itertools import product
import turnstiler_cases as c
from towline_cases import clauses

BACKGROUND=("The shop is closed.","There was a sudden gust.",
    "That draft is saved.","The window is open.","It is almost noon.",
    "The pen has blue ink.","It is getting late.","A bird is on the sill.")
NOUNS=(("a short message","a drawing"),("a typed note","a sketch"),
       ("a written answer","a picture"),("a reply","an illustration"))
FORMS=(
    ("Send me {}.","Do not send me {}."),
    ("Give me {} now.","Do not give me {} now."),
    ("I need {}.","I do not need {}."),
    ("I would like {}.","I would not like {}."),
    ("Please prepare {}.","Please do not prepare {}."),
    ("I want you to make {}.","I don't want you to make {}."),
    ("Do make {}.","Don't make {}."),
    ("Go ahead and send {}.","Hold off on sending {}."))
OUTSIDE=("I left the book on the table.","The room is a bit cold.",
    "The last chapter went quickly.","The story began on a farm.",
    "The picture on this page looks familiar.","I can see the keyboard.",
    "I have the old letter here.","The curtains are open.")
NEW=(("a reply","a picture"),("a typed note","an illustration"),
     ("a written answer","a sketch"),("a short message","a drawing"))
HELD=(
    ("I need {} now.","I don't need {} now."),
    ("Do send me {}.","Don't send me {}."),
    ("Please give me {} today.","Please do not give me {} today."),
    ("I'd like to see {}.","I would not like to see {}."),
    ("I want {} now.","I do not want {} now."),
    ("Please send {}.","Please don't send {}."),
    ("I would welcome {}.","I would rather skip {}."),
    ("Go ahead and make {}.","Hold off on making {}."))
METHODS=("original","repeat","joint")


def responses(background,nouns,frame,reverse,joint):
    ask=[frame[0].format(q) for q in nouns]
    no=[frame[1].format(q) for q in nouns]
    out=[]
    for task in range(3):
        lines=no.copy()
        if task:
            lines[task-1]=ask[task-1]
        if task and not joint:lines=[no[task-1],ask[task-1]]
        elif reverse:lines.reverse()
        text=" ".join([background]+lines)
        assert len(clauses(text))==3 and c.old.valid(text)
        out.append((text,task))
    return out


def panel():
    previous=c.deck()
    old={s[3].lower() for s in previous}
    for j,values in enumerate(product(OUTSIDE,NEW,HELD,(0,1))):
        for phrase,task in responses(*values,True):
            assert phrase.lower() not in old
            old.add(phrase.lower())
            previous.append(("outside",j,task,phrase,""))
    assert len(previous)==8344
    return previous


def occur(rows):
    return Counter(tuple(q) for line,_ in rows for q in clauses(line))


def make(i,probe):
    earlier=list(c.old.practice(i))
    assert len(earlier)==6144 and all(y==n%3 for n,(_,y) in enumerate(earlier))
    rng=random.Random(501877+i)
    source=list(product(BACKGROUND,NOUNS,FORMS,(0,1)))
    assert len(source)==512
    rng.shuffle(source)
    points=rng.sample(range(2048),512)
    courses={k:earlier.copy() for k in METHODS}
    for j,values in zip(points,source):
        for name in METHODS[1:]:
            courses[name][3*j:3*j+3]=responses(*values,name=="joint")
    # Each changed row occurs five times. Other indices are identical
    # even when the row chosen by the schedule occurs more often.
    changed=[3*j+u for j in points for u in range(3)]
    common=sorted(set(range(6144))-set(changed))
    queue=changed*5
    rng.shuffle(queue)
    batches=[]
    for j in range(512):
        samples=queue[15*j:15*j+15]+rng.choices(common,k=49)
        rng.shuffle(samples)
        batches.append(samples)
    ids=torch.tensor(batches)
    counts=torch.bincount(ids.flatten(),minlength=6144)
    assert (counts[changed]==5).all()
    active=set(tuple(v) for v in changed_rows(courses["joint"],changed))
    # Compare complete clauses. Vocabulary alone is too weak a check.
    for name in METHODS[1:]:
        selected=[courses[name][j] for j in changed]
        assert occur(selected)==occur([courses["joint"][j] for j in changed])
        assert not {line.lower()for line,_ in selected}&{q[3].lower()for q in probe}
    for name in METHODS:
        z=courses[name]
        assert [q[1]for q in z]==[q[1]for q in earlier]
        assert not {line.lower()for line,_ in z}&{q[3].lower()for q in probe[5032:]}
        assert not {tuple(b) for a,_ in z for b in clauses(a)}&{
            tuple(b)for q in probe[6808:]for b in clauses(q[3])[1:]}
    assert len(active)==136
    return courses,ids,changed


def changed_rows(course,ids):
    for j in ids:
        for q in clauses(course[j][0]):yield q
