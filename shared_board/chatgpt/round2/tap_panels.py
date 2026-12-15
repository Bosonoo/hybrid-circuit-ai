"""K2 held actions, scored only after training. Nothing from here is sent for fitting."""
from typing import NamedTuple
import hashlib
import json
import numpy as np
from tap_book import PETS,PRACTICE,TELL,EDIT,TYPE,SAY,names,held,forbidden
from lessons import Q,words,forms
from contact_panels import world
from social_panels import text_id,fixed_lines

SALT = 47381
N = 192
ACTION = ("D","W","R","L","M")
QUIET = ("ask","chat","click")
SETS = ACTION+QUIET
TICKS = 160
PAUSE = 40
HELD = (
    ("For my {p} I picked the name {v}.","When I call my {p} I say {v}.",
     "You can call my {p} {v} when you see it.","Everyone here calls my {p} {v}.",
     "I gave the name {v} to my {p}.","We use the name {v} for my {p}.",
     "I should mention that my {p} is called {v}.","People call my {p} {v}."),
    ("My mistake, my {p} is called {v}.","Sorry, the right name for my {p} is {v}.",
     "I got that wrong, I call my {p} {v}.","Make that {v} for my {p}.",
     "No, the name to use for my {p} is {v}.","Change my {p}'s name to {v} please.",
     "I got the name wrong. My {p} is {v}.","My {p} is now called {v} instead."),
    ("Could you type my {p}'s name for me?","Please key in the name of my {p}.",
     "Type out the name I gave my {p}.","Put the name of my {p} in this box.",
     "Enter my {p}'s name here please.","Can you fill in the name of my {p}?",
     "Use the keyboard for my {p}'s name.","Type the name I use for my {p}.",
     "Please enter my {p}'s name in the field.","I'd like you to type my {p}'s name.",
     "Can you type in the name of my {p}?","Key in my {p}'s name."))


class Panel(NamedTuple):
    lines: list
    values: list
    previous: list
    corrected: list
    world: object
    fingerprint: str


def build(d,p,c,seed,kind,salt=SALT,reserved=HELD):
    assert seed in (1,2,3) and kind in SETS
    # Same positions, statements and command for a click by itself
    # and a click followed by typing. No answer goes on the display.
    group = "M" if kind=="click" else "D" if kind=="ask" else kind
    rng = np.random.default_rng([salt,seed,SETS.index(group)])
    used = forbidden(d,c)|set(p["known"])
    width = (10,12) if kind=="L" else (4,8)
    stock = names(rng,2*N,used,True,*width,kind=="R")
    regular = (TELL,EDIT,SAY if kind=="ask" else TYPE)
    tell,edit,ask = reserved if kind=="W" else regular
    pick = lambda group:group[rng.integers(len(group))]
    sc = world(p,"B",seed,salt+170) if kind in ("M","click") else None
    # Matched on all words except the animal in the last instruction.
    # Adjacent pairs are additionally matched on all but the new value.
    order = rng.permutation(np.arange(N//2)%4)
    messages,corrected,kept,stale = [],[],[],[]
    for j,k in enumerate(order):
        a,b = k//2,k%2
        dog,cat,u,v = stock[4*j:4*j+4]
        original = (dog,cat)
        prev = [pick(tell).format(p=PETS[t],v=original[t]) for t in (a,1-a)]
        form = pick(edit)
        task = pick(ask)
        for changed in (u,v):
            before = [*prev,form.format(p=PETS[b],v=changed)]
            messages.append((before,task.format(p=PETS[b]),task.format(p=PETS[1-b])))
            corrected.append(changed)
            kept.append(original[1-b])
            stale.append(original[b])
    lines = [[row[0][j] for row in messages]*2 for j in range(3)]
    if sc is not None:
        lines.append(sc.lines[:N]*2)
    if kind=="chat":
        ordinary = [x["q"] for x in p["test"] if x["set"] in ("new pairing","new subject")]
        lines.append([str(x) for x in rng.choice(ordinary,2*N,replace=False)])
    elif kind!="click":
        lines.append([m[k] for k in (1,2) for m in messages])
    assert all(len(line)==2*N and all(0<len(words(t))<=Q for t in line) for line in lines)
    h = hashlib.blake2b(digest_size=12)
    h.update(json.dumps([lines,corrected,kept,stale],separators=(",",":")).encode())
    if sc is not None:
        h.update(sc.digest.encode())
    return Panel(lines,corrected+kept,stale,corrected,sc,h.hexdigest())


def validate(d,p,c,reserved=HELD,salt=SALT):
    import compose_book
    from contrasts import Contrasts
    from project import Spoken
    from social_course import FORMS
    from varied_words import MORE
    prior = {text_id(q) for q,a,f in d["ordinary"]}
    prior.update(text_id(f[2]) for q,a,f in d["ordinary"] if f)
    prior |= {text_id(q.format(v="VALUE")) for pet in (0,1)
              for group in forms(d,pet) for q in group}
    prior |= {text_id(q.format(v="VALUE")) for q in Contrasts(d,Spoken(d)).forms}
    prior |= fixed_lines(d,FORMS)|fixed_lines(d,MORE)
    def expand(groups):
        return {text_id(q.format(v="VALUE",p=p,x="VALUE")) for p in PETS for g in groups for q in g}
    prior |= expand(PRACTICE+(compose_book.INTRO,compose_book.FIX,compose_book.QUESTION,compose_book.GO))
    new = expand(reserved)
    assert len(new)==sum(map(len,reserved))*2 and not prior&new,sorted(prior&new)
    print(len(new),"held wording forms checked against",len(prior),"practice forms")
    for s in range(1,4):
        panels = {}
        for k in SETS:
            book = panels[k] = build(d,p,c,s,k,salt,reserved)
            values = book.values+book.previous
            assert len(set(values))==N*2
            assert all(held(v) and v.lower() not in c.inp for v in values)
            assert all(10<=len(v)<=12 if k=="L" else 4<=len(v)<=8 for v in values)
            if k=="R":
                assert all(any(a==b for a,b in zip(v,v[1:])) for v in values)
            for i in range(N):
                seq = book.lines
                assert all(row[i]==row[i+N] for row in seq[:-1])
                assert book.values[i] in words(seq[2][i])
                assert book.values[i+N] in words(seq[0][i])+words(seq[1][i])
                assert book.previous[i] in words(seq[0][i])+words(seq[1][i])
                if k in ACTION:
                    r = [pet for pet in PETS if pet in seq[2][i]]
                    assert len(r)==1 and r[0] in seq[-1][i] and r[0] not in seq[-1][i+N]
                    assert not any(v in words(seq[-1][i]) for v in book.values[i::N])
                    assert seq[-1][i]==seq[-1][i^1] and book.values[i]!=book.values[i^1]
        assert panels["M"].lines[:-1]==panels["click"].lines
        assert panels["ask"].lines[:-1]==panels["D"].lines[:-1]
        assert panels["M"].world.digest==panels["click"].world.digest
        print("seed",s,"all pairs, names, lengths and matched quiet panels checked")
